# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 20 gate: ``bf16_grouped_gelu_expert_gemm`` at the released shape (JSON out).

256 experts x (4096 -> 1920 -> 4096), weights ``[E, in, out]``, exact-erf GELU in BF16.

Gates (``pass`` must all be true):

* ``gelu``: the activation applied to the BF16 GEMM output and its backward are
  ATen's exact-erf kernels; checked byte-equal over all BF16 inputs. (Triton's
  libdevice ``erf`` is linked flush-to-zero and differs from ATen's ``erff``, so the
  GELU is not fused into the GEMM epilogue.)
* ``forward_invariance``: a routed row's bytes do not change with the batch, the token
  order or the load of other experts.
* ``backward``: run-to-run identical dX / dW / LoRA grads; dX rows invariant to token order;
  ``dW[e]`` unchanged when only other experts' rows change; empty experts get zero dW.
* ``lora_zero_b``: adapters with ``B = 0`` reproduce the base output.
* ``accuracy``: forward vs the golden (``torch.matmul`` FP32 per expert), relative L2
  below ``ACCURACY_REL_L2``; backward vs an FP32 autograd reference is reported only.
* ``real`` (with ``--checkpoint``): real block-1 experts on real block-1 inputs vs golden,
  same bound, plus invariance to the token order.
* ``timing``: forward / backward / LoRA overhead, TFLOP/s.

Architecture: Triton grouped GEMM. SM100 uses TMA gather + warp specialisation (not for
LoRA GEMMs); SM90 uses ``index_select`` + 8 warps without warp specialisation. Same tiles
and K order, different MMA instructions: SM90 and SM100 bytes are not claimed equal; every
gate is within one arch.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from _moe_common import (
    bits_equal,
    checkpoint_root,
    diff_stats,
    env_info,
    real_moe_inputs,
    time_cuda,
    within,
    write_json,
)

E, K, H, FF, RANK = 256, 8, 4096, 1920, 16
BF = torch.bfloat16
ACCURACY_REL_L2 = 5e-3  # same bound as tests/models/vidu_s3/test_vs3_grouped_gelu_gemm.py


def _ids(t: int, seed: int, experts: int = E) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(t, experts, generator=g, device="cuda").argsort(-1)[:, :K].contiguous()


def _x(t: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed + 7)
    return torch.randn(t, H, generator=g, device="cuda").to(BF)


def _lora(seed: int, zero_b: bool = False):
    from rl_engine.reference.vidu_s3 import ops

    g = torch.Generator(device="cuda").manual_seed(seed)

    def mk(*shape, scale):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(BF)

    bs = 0.0 if zero_b else 0.02
    return ops.ExpertLoRA(
        mk(E, H, RANK, scale=H**-0.5), mk(E, RANK, FF, scale=bs),
        mk(E, FF, RANK, scale=FF**-0.5), mk(E, RANK, H, scale=bs), 2.0,
    )  # fmt: skip


def _run(x, ids, fc1, fc2, lora=None):
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.models.vidu_s3.moe import MoEWeights, experts_strict

    plan = build_plan_cuda(ids, E, K)
    w = MoEWeights(None, None, None, fc1, fc2, K, lora)  # type: ignore[arg-type]
    return experts_strict(x, w, plan), plan


def gelu_gate(out: dict) -> bool:
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg

    xb = torch.arange(0, 65536, device="cuda", dtype=torch.int32).to(torch.int16).view(BF)

    def same(got, ref):  # bits equal; NaN in the same places (payloads may differ)
        nan = ref.isnan()
        return torch.equal(got.isnan(), nan) and bits_equal(got[~nan], ref[~nan])

    res = {"forward": same(gg.gelu(xb), F.gelu(xb))}
    bwd = True
    for dy in (1.0, -0.3125, 3.0e-3, 17.5, -2.0e4):
        d = torch.full_like(xb, dy)
        bwd &= same(gg.gelu_backward(d, xb), torch.ops.aten.gelu_backward(d, xb))
    res["backward"] = bwd
    out["gelu"] = res
    return all(res.values())


def forward_gates(out: dict, fc1, fc2) -> bool:
    from rl_engine.reference.vidu_s3 import ops

    t = 1024
    x, ids = _x(t, 1), _ids(t, 1)
    with torch.no_grad():
        full, plan = _run(x, ids, fc1, fc2)
        full_t = full[plan.inv]
        perm = torch.randperm(t, device="cuda")
        y, p = _run(x[perm].contiguous(), ids[perm].contiguous(), fc1, fc2)
        inv = {"token_order": bits_equal(y[p.inv], full_t[perm])}
        for n in (1, 3, 100):
            y, p = _run(x[:n].contiguous(), ids[:n].contiguous(), fc1, fc2)
            inv[f"batch_{n}"] = bits_equal(y[p.inv], full_t[:n])
        skew = ids.clone()
        skew[3:] = _ids(t - 3, 9, experts=K + 1)
        y, p = _run(x, skew, fc1, fc2)
        inv["other_expert_load"] = bits_equal(y[p.inv][:3], full_t[:3])
        out["forward_invariance"] = inv
        ref = ops.expert_mlp(x, fc1, fc2, ops.Routing(torch.ones(t, K, device="cuda"), ids, ids))
        out["accuracy_random"] = diff_stats(full_t, ref)
        lz = _lora(3, zero_b=True)
        y0, _ = _run(x, ids, fc1, fc2, lz)
        out["lora_zero_b"] = torch.equal(y0, full)
        lo = _lora(3)
        yl, pl = _run(x, ids, fc1, fc2, lo)
        out["accuracy_lora"] = diff_stats(
            yl[pl.inv],
            ops.expert_mlp(x, fc1, fc2, ops.Routing(torch.ones(t, K, device="cuda"), ids, ids), lo),
        )
    close = within(ACCURACY_REL_L2, out["accuracy_random"], out["accuracy_lora"])
    return all(inv.values()) and out["lora_zero_b"] and close


def backward_gates(out: dict, fc1, fc2) -> bool:
    t = 512
    x, ids = _x(t, 2), _ids(t, 2)
    g = torch.Generator(device="cuda").manual_seed(22)
    dy_tok = (torch.randn(t, K, H, generator=g, device="cuda") * 0.05).to(BF)
    lo = _lora(4)

    def run(xin, idsin, dyin, lora_mode):
        p1 = fc1.detach().requires_grad_(not lora_mode)
        p2 = fc2.detach().requires_grad_(not lora_mode)
        lp = None
        if lora_mode:
            lp = type(lo)(*[q.detach().clone().requires_grad_(True) for q in lo[:4]], lo.scale)
        xr = xin.clone().requires_grad_(True)
        y, plan = _run(xr, idsin, p1, p2, lp)
        d = torch.empty_like(y)
        d[plan.inv.reshape(-1)] = dyin.reshape(-1, H)
        y.backward(d)
        gr = [q.grad for q in lp[:4]] if lp is not None else [p1.grad, p2.grad]
        p1.grad = p2.grad = None
        return xr.grad, gr

    res: dict = {}
    for mode in (False, True):
        tag = "lora" if mode else "base"
        dx, gw = run(x, ids, dy_tok, mode)
        dx2, gw2 = run(x, ids, dy_tok, mode)
        res[f"{tag}_deterministic"] = bits_equal(dx, dx2) and all(
            bits_equal(a, b) for a, b in zip(gw, gw2)
        )
        perm = torch.randperm(t, device="cuda")
        dxp, _ = run(x[perm].contiguous(), ids[perm].contiguous(), dy_tok[perm].contiguous(), mode)
        res[f"{tag}_dx_token_order"] = bits_equal(dxp, dx[perm])
        keep = (ids < 128).all(-1)
        other = ids.clone()
        other[~keep] = _ids(int((~keep).sum()), 5, experts=128) + 128
        _, ga = run(x[keep].contiguous(), ids[keep].contiguous(), dy_tok[keep].contiguous(), mode)
        _, gb = run(x, other, dy_tok, mode)
        res[f"{tag}_dw_isolated_per_expert"] = all(
            bits_equal(a[:128], b[:128]) for a, b in zip(ga, gb)
        )
        if not mode:
            # Uniform draws reach every expert, so route around the last eight on purpose.
            res["empty_experts"] = 8
            _, g_sparse = run(x, _ids(t, 6, experts=E - 8), dy_tok, mode)
            res["empty_expert_dw_zero"] = all(bool((q[E - 8 :] == 0).all()) for q in g_sparse)
            # FP32 reference for dX and dW of four experts.
            xs = x.float().requires_grad_(True)
            w1 = fc1.float().requires_grad_(True)
            w2 = fc2.float().requires_grad_(True)
            outs = torch.zeros(t, K, H, device="cuda")
            for e in torch.unique(ids).tolist():
                tok, slot = (ids == e).nonzero(as_tuple=True)
                outs = outs.index_put((tok, slot), F.gelu(xs[tok] @ w1[e]) @ w2[e])
            (outs * dy_tok.float()).sum().backward()
            res["accuracy_dx"] = diff_stats(dx, xs.grad)
            res["accuracy_dw1_first4"] = diff_stats(gw[0][:4], w1.grad[:4])
            res["accuracy_dw2_first4"] = diff_stats(gw[1][:4], w2.grad[:4])
            del xs, w1, w2, outs
            torch.cuda.empty_cache()
    out["backward"] = res
    return all(v for k, v in res.items() if isinstance(v, bool))


def real_gate(out: dict, ckpt) -> None:
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda
    from rl_engine.models.vidu_s3.moe import MoEWeights
    from rl_engine.reference.vidu_s3 import ops

    x, wd = real_moe_inputs(ckpt)
    w = MoEWeights.from_block(wd)
    feats = F.gelu(F.linear(x, w.proj))
    routing = route_cuda(F.linear(feats.float(), w.gate.float()), w.expert_bias, K)
    with torch.no_grad():
        y, plan = _run(x, routing.indices, w.fc1, w.fc2)
        ref = ops.expert_mlp(x, w.fc1, w.fc2, routing)
        res = {"tokens": x.shape[0], "experts_vs_golden": diff_stats(y[plan.inv], ref)}
        res["moe_out_vs_golden"] = diff_stats(
            ops.combine(y[plan.inv], routing.weights), ops.combine(ref, routing.weights)
        )
        perm = torch.randperm(x.shape[0], device="cuda")
        yp, pp = _run(x[perm].contiguous(), routing.indices[perm].contiguous(), w.fc1, w.fc2)
        res["token_order_invariant"] = bits_equal(yp[pp.inv], y[plan.inv][perm])
    res["source"] = "golden blocks 0-1 on released weights, random latents"
    out["real_block1"] = res
    out["timing_real_weights"] = timing(w.fc1, w.fc2, tokens=(x.shape[0],), lora=False)


def timing(fc1, fc2, tokens=(512, 4096, 16384), lora=True) -> list[dict]:
    from rl_engine.reference.vidu_s3 import ops

    rows = []
    for t in tokens:
        x, ids = _x(t, 11), _ids(t, 11)
        flops = 2 * t * K * (H * FF * 2)
        with torch.no_grad():
            fwd = time_cuda(lambda: _run(x, ids, fc1, fc2), iters=10)
        r = {"tokens": t, "rows": t * K, "fwd_ms": fwd, "fwd_tflops": flops / fwd / 1e9}
        if t <= 4096:
            routing = ops.Routing(None, ids, None)  # type: ignore[arg-type]
            r["golden_torch_loop_ms"] = time_cuda(
                lambda: ops.expert_mlp(x, fc1, fc2, routing), iters=3, warmup=1
            )
        if lora:
            lo = _lora(5)
            with torch.no_grad():
                r["fwd_lora_ms"] = time_cuda(lambda: _run(x, ids, fc1, fc2, lo), iters=10)
            xr = x.clone().requires_grad_(True)
            y, plan = _run(xr, ids, fc1, fc2, None)
            dy = torch.randn_like(y)
            r["bwd_dx_ms"] = time_cuda(
                lambda: torch.autograd.grad(y, xr, dy, retain_graph=True), iters=5
            )
            r["bwd_dx_tflops"] = flops / r["bwd_dx_ms"] / 1e9
            p1, p2 = fc1.detach().requires_grad_(True), fc2.detach().requires_grad_(True)
            y2, _ = _run(xr, ids, p1, p2, None)
            r["bwd_dx_dw_ms"] = time_cuda(
                lambda: torch.autograd.grad(y2, (xr, p1, p2), dy, retain_graph=True), iters=3
            )
            r["bwd_dx_dw_tflops"] = 2 * flops / r["bwd_dx_dw_ms"] / 1e9
            del y, y2, p1, p2
        rows.append(r)
        torch.cuda.empty_cache()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()
    out: dict = {"row": 20, "env": env_info()}
    from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg

    out["contract"] = gg.ARITHMETIC_CONTRACT
    ok = gelu_gate(out)
    g = torch.Generator(device="cuda").manual_seed(0)
    fc1 = (torch.randn(E, H, FF, generator=g, device="cuda") / H**0.5).to(BF)
    fc2 = (torch.randn(E, FF, H, generator=g, device="cuda") / FF**0.5).to(BF)
    ok &= forward_gates(out, fc1, fc2)
    ok &= backward_gates(out, fc1, fc2)
    if not a.skip_timing:
        out["timing"] = timing(fc1, fc2)
    del fc1, fc2
    torch.cuda.empty_cache()
    ckpt = checkpoint_root(a.checkpoint)
    if ckpt is not None:
        real_gate(out, ckpt)
        real = out["real_block1"]
        ok &= real["token_order_invariant"]
        ok &= within(ACCURACY_REL_L2, real["experts_vs_golden"], real["moe_out_vs_golden"])
    else:
        out["real_block1"] = "skipped: no checkpoint"
    out["pass"] = bool(ok)
    write_json(a.out, out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
