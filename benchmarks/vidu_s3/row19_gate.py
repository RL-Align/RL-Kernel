# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 19 gate: ``moe_dispatch_combine_fixed_order`` (one GPU, JSON out).

Gates (``pass`` must all be true):

* ``plan``: ``moe_route_plan`` (top-8) == golden ``build_plan`` (stable sort) for uniform,
  skewed (empty experts) and tiny batches, T up to 65536.
* ``combine``: ``moe_fma_combine`` == golden ``ops.combine`` (correctly rounded fma in slot
  order, one cast) bitwise, including the double-rounding counterexample.
* ``backward``: ``moe_fma_combine_backward`` (d_values, pinned-tree d_weights) and the
  top-8 ``moe_slot_sum`` fan-in == golden bitwise.
* ``invariance``: a token's combine bytes do not change with the batch, token order or the
  load of other experts.
* ``real`` (with ``--checkpoint``): block-1 routing of real inputs, expert values from the
  real experts, combine == golden.
* ``timing``: achieved bandwidth (memory bound).

Architecture: all three kernels are plain CUDA with no arch-specific instructions; the
bitwise gates are expected to hold on SM90 and SM100 alike.
"""

from __future__ import annotations

import argparse

import torch
from _moe_common import (
    bits_equal,
    checkpoint_root,
    env_info,
    real_moe_inputs,
    time_cuda,
    write_json,
)

E, K, H = 256, 8, 4096
BF = torch.bfloat16
DR_VALUES = (1.0, 205 / 128)
DR_WEIGHTS = (1 + 2**-8, 10475530 * 2.0**-48)


def _ids(t: int, seed: int, experts: int = E) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(t, experts, generator=g, device="cuda").argsort(-1)[:, :K].contiguous()


def _weights(t: int, seed: int) -> torch.Tensor:
    from rl_engine.reference.vidu_s3 import ops

    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    w = torch.rand(t, K, generator=g, device="cuda")
    return w / ops.slot_sum(w)


def plan_gates(out: dict) -> bool:
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan

    rows, ok = [], True
    for t, experts in ((0, E), (1, E), (333, 12), (4096, E), (65536, E), (65536, 9)):
        ids = _ids(t, t + experts, experts)
        got, ref = build_plan_cuda(ids, E, K), build_plan(ids, E, top_k=K)
        r = {
            "tokens": t,
            "experts_used": experts,
            "equal": torch.equal(got.perm, ref.perm) and torch.equal(got.inv, ref.inv)
            and torch.equal(got.expert_offsets, ref.expert_offsets)
            and torch.equal(got.token, ref.token),
            "empty_experts": int((got.expert_offsets[1:] == got.expert_offsets[:-1]).sum()),
        }  # fmt: skip
        rows.append(r)
        ok &= r["equal"]
    out["plan"] = rows
    return ok


def combine_gates(out: dict) -> bool:
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import (
        dispatch_backward_rows_cuda,
        fma_combine_backward_cuda,
        fma_combine_cuda,
    )
    from rl_engine.reference.vidu_s3 import ops

    rows, ok = [], True
    for t in (1, 77, 4096):
        plan = build_plan_cuda(_ids(t, t), E, K)
        g = torch.Generator(device="cuda").manual_seed(t)
        vals = (torch.randn(plan.rows, H, generator=g, device="cuda") * 3).to(BF)
        w = _weights(t, t)
        per_slot = vals[plan.inv]
        r = {
            "tokens": t,
            "combine": bits_equal(fma_combine_cuda(vals, plan, w), ops.combine(per_slot, w)),
        }
        dout = torch.randn(t, H, generator=g, device="cuda").to(BF)
        dv, dw = fma_combine_backward_cuda(dout, vals, plan, w)
        rdv, rdw = ops.combine_backward(dout, per_slot, w)
        r["d_values"] = bits_equal(dv[plan.inv], rdv)
        r["d_weights"] = bits_equal(dw, rdw)
        r["dispatch_backward"] = bits_equal(
            dispatch_backward_rows_cuda(dv, plan), ops.dispatch_backward(rdv)
        )
        rows.append(r)
        ok &= all(v for k, v in r.items() if k != "tokens")
    out["combine"] = rows

    ids = torch.tensor([[3, 9] + list(range(20, 26))], device="cuda")
    plan = build_plan_cuda(ids, E, K)
    vals = torch.zeros(plan.rows, H, dtype=BF, device="cuda")
    vals[plan.inv[0, 0]], vals[plan.inv[0, 1]] = DR_VALUES
    w = torch.zeros(1, K, device="cuda")
    w[0, :2] = torch.tensor(DR_WEIGHTS)
    ce = fma_combine_cuda(vals, plan, w)[0, 0].item()
    out["double_rounding_counterexample"] = {
        "cuda": ce,
        "golden": ops.combine(vals[plan.inv], w)[0, 0].item(),
        "released_b200": 1.0078125,
        "old_float64_golden": 1.0,
    }
    ok &= ce == 1.0078125

    t = 2048
    ids = _ids(t, 3)
    g = torch.Generator(device="cuda").manual_seed(3)
    tok_vals = (torch.randn(t, K, H, generator=g, device="cuda") * 2).to(BF)
    w = _weights(t, 3)

    def run(sel_ids, sel_vals, sel_w):
        p = build_plan_cuda(sel_ids, E, K)
        rows_ = torch.empty(p.rows, H, dtype=BF, device="cuda")
        rows_[p.inv.reshape(-1)] = sel_vals.reshape(-1, H)
        return fma_combine_cuda(rows_, p, sel_w)

    full = run(ids, tok_vals, w)
    perm = torch.randperm(t, device="cuda")
    skew = ids.clone()
    skew[5:] = _ids(t - 5, 9, experts=10)
    inv = {
        "token_order": torch.equal(run(ids[perm], tok_vals[perm], w[perm]), full[perm]),
        "batch_subset": torch.equal(run(ids[:5], tok_vals[:5], w[:5]), full[:5]),
        "other_expert_load": torch.equal(run(skew, tok_vals, w)[:5], full[:5]),
    }
    out["invariance"] = inv
    return ok and all(inv.values())


def real_gate(out: dict, ckpt) -> bool:
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import fma_combine_cuda, route_cuda
    from rl_engine.models.vidu_s3.moe import MoEWeights, experts_strict
    from rl_engine.reference.vidu_s3 import ops

    x, wd = real_moe_inputs(ckpt)
    w = MoEWeights.from_block(wd)
    feats = torch.nn.functional.gelu(torch.nn.functional.linear(x, w.proj))
    logits = torch.nn.functional.linear(feats.float(), w.gate.float())
    routing = route_cuda(logits, w.expert_bias, K)
    plan = build_plan_cuda(routing.indices, E, K)
    with torch.no_grad():
        vals = experts_strict(x, w, plan)
    got = fma_combine_cuda(vals, plan, routing.weights)
    ref = ops.combine(vals[plan.inv], routing.weights)
    counts = (plan.expert_offsets[1:] - plan.expert_offsets[:-1]).float()
    out["real_block1"] = {
        "tokens": x.shape[0],
        "combine_equal_golden": bits_equal(got, ref),
        "empty_experts": int((counts == 0).sum()),
        "rows_per_expert": {"min": counts.min().item(), "max": counts.max().item(),
                            "mean": counts.mean().item()},  # fmt: skip
        "source": "golden blocks 0-1 on released weights, random latents",
    }
    return out["real_block1"]["combine_equal_golden"]


def timing(out: dict) -> None:
    from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
    from rl_engine.kernels.ops.cuda.moe.vidu_moe import fma_combine_backward_cuda, fma_combine_cuda
    from rl_engine.reference.vidu_s3 import ops

    rows = []
    for t in (1024, 4096, 16384):
        ids = _ids(t, 1)
        plan = build_plan_cuda(ids, E, K)
        vals = torch.randn(plan.rows, H, device="cuda").to(BF)
        w = _weights(t, 1)
        dout = torch.randn(t, H, device="cuda").to(BF)
        comb = time_cuda(lambda: fma_combine_cuda(vals, plan, w))
        bwd = time_cuda(lambda: fma_combine_backward_cuda(dout, vals, plan, w))
        byt_c = plan.rows * H * 2 + t * H * 2 + t * K * 12
        byt_b = plan.rows * H * 2 * 2 + t * H * 2 + t * K * 16
        rows.append({
            "tokens": t,
            "plan_ms": time_cuda(lambda: build_plan_cuda(ids, E, K)),
            "plan_torch_sort_ms": time_cuda(lambda: ids.reshape(-1).sort(stable=True)),
            "combine_ms": comb,
            "combine_GBps": byt_c / comb / 1e6,
            "combine_golden_ms": time_cuda(lambda: ops.combine(vals[plan.inv], w), iters=3),
            "combine_backward_ms": bwd,
            "combine_backward_GBps": byt_b / bwd / 1e6,
        })  # fmt: skip
    out["timing"] = rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None)
    a = ap.parse_args()
    out: dict = {"row": 19, "env": env_info()}
    ok = plan_gates(out)
    ok &= combine_gates(out)
    ckpt = checkpoint_root(a.checkpoint)
    if ckpt is not None:
        ok &= real_gate(out, ckpt)
    else:
        out["real_block1"] = "skipped: no checkpoint"
    timing(out)
    out["pass"] = bool(ok)
    write_json(a.out, out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
