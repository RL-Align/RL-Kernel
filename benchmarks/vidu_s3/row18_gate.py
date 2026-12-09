# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 18 gate: Vidu S3 router ``moe_router_sigmoid_top8`` (one GPU, JSON out).

Gates (``pass`` must all be true):

* ``select_bitwise``: CUDA ``vidu_router_topk`` == golden ``route_from_logits`` (ids,
  weight bits, margin bits) at several token counts, random and saturated logits.
* ``ties``: constructed exact ties (top and k-boundary) resolve to the lower id and equal
  the golden; ``torch.topk``'s different tie order is recorded as an observation.
* ``replay_backward_bitwise``: R3 replay weights and ``route_backward`` == golden.
* ``chain_invariance``: the full router (proj GEMM + GELU + FP32 gate GEMM + selection)
  gives identical logits / ids / weights for a token whatever the batch and its order.
* ``real`` (with ``--checkpoint``): block-1 router on real weights and block-1 inputs:
  kernel == golden on the same logits; near-tie counts; selection agreement with the
  torch-GEMM golden router; timing.

Architecture: the selection kernel is plain CUDA (any SM); the router GEMMs are the
Triton grouped GEMM (SM90 and SM100 paths differ: warp specialisation and TMA gather on
SM100 only), so SM90 logits bits are not claimed equal to SM100's.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F
from _moe_common import (
    bits_equal,
    checkpoint_root,
    diff_stats,
    env_info,
    real_moe_inputs,
    time_cuda,
    write_json,
)

E, K, H = 256, 8, 4096


def _logits(t: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, E, generator=g, device="cuda") * 3
    if t > 2:
        x[0, :4] = torch.tensor([88.0, -104.0, math.inf, -math.inf], device="cuda")
    return x


def select_gates(out: dict) -> bool:
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import (
        route_backward_cuda,
        route_cuda,
        route_replay_cuda,
    )
    from rl_engine.reference.vidu_s3 import ops

    ok = True
    rows = []
    for t in (1, 7, 4096, 65536):
        logits = _logits(t, t)
        bias = torch.randn(E, device="cuda") * 0.01
        got, ref = route_cuda(logits, bias, K), ops.route_from_logits(logits, bias, K)
        r = {
            "tokens": t,
            "ids": torch.equal(got.indices, ref.indices),
            "weights": bits_equal(got.weights, ref.weights),
            "margin": bits_equal(got.margin, ref.margin),
        }
        rp_ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(min(t, 512))])
        lg = logits[: rp_ids.shape[0]]
        r["replay"] = bits_equal(
            route_replay_cuda(lg, rp_ids).weights, ops.route_replay(lg, rp_ids).weights
        )
        gw = torch.randn(rp_ids.shape, device="cuda")
        r["backward"] = bits_equal(
            route_backward_cuda(lg, rp_ids, gw), ops.route_backward(lg, rp_ids, gw)
        )
        rows.append(r)
        ok &= all(v for k, v in r.items() if k != "tokens")
    out["select_bitwise"] = rows

    # Ties: five experts tied at the top (odd rows) or straddling the k boundary (even rows).
    t = 2048
    logits = _logits(t, 77)
    bias = torch.zeros(E, device="cuda")
    g = torch.Generator().manual_seed(77)
    for row in range(t):
        tied = torch.randperm(E, generator=g)[:5].cuda()
        logits[row, tied] = logits[row].max() + 1 if row % 2 else logits[row].topk(K).values[-1]
    got, ref = route_cuda(logits, bias, K), ops.route_from_logits(logits, bias, K)
    keys = logits.sigmoid() + bias
    tk = keys.topk(K, dim=-1).indices
    sel_keys = keys.gather(-1, got.indices)
    same = sel_keys[:, 1:] == sel_keys[:, :-1]
    ties = {
        "equal_golden": torch.equal(got.indices, ref.indices)
        and bits_equal(got.weights, ref.weights),
        "ids_ascend_within_ties": bool((got.indices[:, 1:] > got.indices[:, :-1])[same].all()),
        "boundary_ties_margin0": int((got.margin == 0).sum()),
        "observation_torch_topk_rows_with_other_slot_order": int((tk != got.indices).any(-1).sum()),
        "observation_torch_topk_rows_with_other_set": int(
            (tk.sort(-1).values != got.indices.sort(-1).values).any(-1).sum()
        ),
        "rows": t,
    }
    out["ties"] = ties
    ok &= ties["equal_golden"] and ties["ids_ascend_within_ties"]
    return ok


def chain_gates(out: dict, proj, gate, bias, x) -> bool:
    from rl_engine.models.vidu_s3.moe import _RouterFn

    w, ids, logits, _ = _RouterFn.apply(x, proj, gate, bias, K, None)
    perm = torch.randperm(x.shape[0], device="cuda")
    w2, ids2, logits2, _ = _RouterFn.apply(x[perm].contiguous(), proj, gate, bias, K, None)
    sub = [1, 17, 128, 1000]
    res = {
        "permuted": bits_equal(logits2, logits[perm]) and torch.equal(ids2, ids[perm])
        and bits_equal(w2, w[perm]),
    }  # fmt: skip
    for n in sub:
        n = min(n, x.shape[0])
        wn, idn, ln, _ = _RouterFn.apply(x[-n:].contiguous(), proj, gate, bias, K, None)
        res[f"suffix_{n}"] = bits_equal(ln, logits[-n:]) and torch.equal(idn, ids[-n:])
    out["chain_invariance"] = res
    return all(res.values())


def chain_accuracy(proj, gate, bias, x) -> dict:
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda
    from rl_engine.models.vidu_s3.moe import _RouterFn
    from rl_engine.reference.vidu_s3 import ops

    w, ids, logits, margin = _RouterFn.apply(x, proj, gate, bias, K, None)
    ref_logits = F.linear(F.gelu(F.linear(x, proj)).float(), gate.float())
    ref = ops.route_from_logits(ref_logits, bias, K)
    same_set = (ids.sort(-1).values == ref.indices.sort(-1).values).all(-1)
    on_ref = route_cuda(ref_logits, bias, K)
    keys = logits.sigmoid() + bias
    top = keys.sort(-1, descending=True).values[:, : K + 1]
    ulp = (torch.nextafter(top, torch.full_like(top, math.inf)) - top)[:, K - 1]
    return {
        "tokens": x.shape[0],
        "logits_vs_cublas_fp32": diff_stats(logits, ref_logits),
        "selection_set_agreement_vs_torch_gemm_golden": same_set.float().mean().item(),
        "selection_slot_order_agreement": (ids == ref.indices).all(-1).float().mean().item(),
        "kernel_equals_golden_on_same_logits": torch.equal(on_ref.indices, ref.indices)
        and bits_equal(on_ref.weights, ref.weights),
        "near_ties": {
            "exact_tie_at_boundary(margin==0)": int((margin == 0).sum()),
            "margin<=1ulp": int((margin <= ulp).sum()),
            "margin<=16ulp": int((margin <= 16 * ulp).sum()),
            "margin<1e-4": int((margin < 1e-4).sum()),
            "margin<1e-3": int((margin < 1e-3).sum()),
            "exact_ties_inside_top8_rows": int((top[:, 1:K] == top[:, : K - 1]).any(-1).sum()),
            "margin_quantiles": torch.quantile(
                margin.double(),
                torch.tensor([0.0, 0.001, 0.01, 0.1, 0.5], dtype=torch.float64, device="cuda"),
            ).tolist(),
        },
        "flipped_rows_margin_max": margin[~same_set].max().item() if (~same_set).any() else None,
    }


def timings(proj, gate, bias, x) -> list[dict]:
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import route_cuda
    from rl_engine.models.vidu_s3.moe import _RouterFn
    from rl_engine.reference.vidu_s3 import ops

    rows = []
    for t in (256, 1024, 4096, 16384):
        xt = x.repeat((t + x.shape[0] - 1) // x.shape[0], 1)[:t].contiguous()
        logits = F.linear(F.gelu(F.linear(xt, proj)).float(), gate.float())
        rows.append({
            "tokens": t,
            "select_cuda_ms": time_cuda(lambda: route_cuda(logits, bias, K)),
            "select_torch_ms": time_cuda(
                lambda: (logits.sigmoid() + bias).topk(K, dim=-1)
            ),
            "select_golden_ms": time_cuda(lambda: ops.route_from_logits(logits, bias, K)),
            "chain_strict_ms": time_cuda(lambda: _RouterFn.apply(xt, proj, gate, bias, K, None)),
            "chain_torch_ms": time_cuda(lambda: ops.router(xt, proj, gate, bias, K)),
        })  # fmt: skip
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None, help="Vidu S3 weights root (avatar-pro/...)")
    a = ap.parse_args()
    torch.manual_seed(0)
    out: dict = {"row": 18, "env": env_info()}
    ok = select_gates(out)

    g = torch.Generator(device="cuda").manual_seed(5)
    proj = (torch.randn(H, H, generator=g, device="cuda") / H**0.5).bfloat16()
    gate = (torch.randn(E, H, generator=g, device="cuda") / H**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device="cuda") * 0.01
    x = torch.randn(4096, H, generator=g, device="cuda").bfloat16()
    ok &= chain_gates(out, proj, gate, bias, x)
    out["random_weights"] = chain_accuracy(proj, gate, bias, x)

    ckpt = checkpoint_root(a.checkpoint)
    if ckpt is not None:
        xr, w = real_moe_inputs(ckpt)
        rp, rg, rb = (w["x_mlp.router." + k] for k in ("proj.weight", "gate.weight", "expert_bias"))
        out["real_block1"] = chain_accuracy(rp, rg, rb, xr)
        out["real_block1"]["source"] = "golden blocks 0-1 on released weights, random latents"
        real = {}
        ok &= chain_gates(real, rp, rg, rb, xr)
        out["real_block1"]["chain_invariance"] = real["chain_invariance"]
        ok &= out["real_block1"]["kernel_equals_golden_on_same_logits"]
        out["timing"] = timings(rp, rg, rb, xr)
    else:
        out["real_block1"] = "skipped: no checkpoint"
        out["timing"] = timings(proj, gate, bias, x)
    out["pass"] = bool(ok)
    write_json(a.out, out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
