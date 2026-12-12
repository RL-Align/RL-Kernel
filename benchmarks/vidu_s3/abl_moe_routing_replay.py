# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 48 ablation ``abl_moe_routing_replay``: routing replay (R3) vs recompute.

usage: python benchmarks/vidu_s3/abl_moe_routing_replay.py --out row48.json
           [--checkpoint <Vidu S3 weights root>] [--quick] [--device cuda|cpu]

The rollout routes with some logits and expert bias; the training forward sees slightly
different ones. Two ways to route the training forward are compared against the rollout:

* ``recompute``: select the top-k again from the training logits and bias;
* ``replay`` (R3): keep the rollout's expert ids, recompute only the combine weights from
  the training logits (``ops.route_replay``).

Scenarios (each one table row; every metric is "training arm vs rollout"):

* ``logit_noise``: additive fp32 noise ``sigma`` on the logits (a stand-in for any
  rollout/training numerics gap);
* ``bias_update``: the aux-free load-balancing update moved ``expert_bias`` by ``delta``
  between rollout and training (replay is immune: weights come from unbiased scores);
* ``cublas_batch_shape``: the real GEMM gap: the same router chain evaluated as one batch
  and in small row chunks (cuBLAS picks different tiles), no injected noise;
* ``strict_vs_torch`` (CUDA build only): batch-invariant strict router vs the torch chain;
* ``tie_order``: constructed exact ties at the k boundary, ``torch.topk`` tie order vs the
  strict contract's stable (lower id) order;
* ``near_tie_grid``: planted gaps between the k-th and (k+1)-th key vs noise ``sigma``
  (flip probability surface);
* ``margin_bins``: flips of each scenario binned by the rollout's k-boundary margin.

Arms: synthetic logits (random router weights) and, with ``--checkpoint``, real Pro
block-1 ``x_mlp`` inputs (``_moe_common.real_moe_inputs``; weights stay local and only
statistics are written). Expert-output effect is measured on a small synthetic expert
bank (the real arm is routing-level only).

Acceptance: deterministic output (repeat runs give one digest), not a bitwise gate.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.vidu_s3 import _ablation as A  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

E, K = 256, 8
SIGMAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
DELTAS = (1e-4, 1e-3, 1e-2, 1e-1)
GAPS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
MARGIN_EDGES = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)

NOT_CLAIMED = [
    "No bitwise or accuracy claim: this is a sensitivity study, the numbers describe how "
    "often top-k flips for a given logit/bias perturbation, not what a given engine does.",
    "Noise and bias perturbations are injected stand-ins; only cublas_batch_shape and "
    "strict_vs_torch measure real kernel gaps, on the listed device and torch build.",
    "Real-weight arm covers router inputs of block 1 on random latents (not a rollout "
    "distribution) and reports routing statistics only; expert-output effects are "
    "measured on a small synthetic expert bank.",
    "Nothing here evaluates RL quality: no claim that replay improves reward or stability.",
]


# ----------------------------------------------------------------------------- routing helpers


def topk_routing(logits: torch.Tensor, bias: torch.Tensor, k: int) -> ops.Routing:
    """Rollout engine that selects with ``torch.topk`` (implementation-defined tie order)."""
    scores = logits.sigmoid()
    keys = scores + bias
    top = keys.topk(k + 1, dim=-1)
    idx = top.indices[:, :k]
    weights = scores.gather(-1, idx)
    return ops.Routing(
        weights / ops.slot_sum(weights), idx, logits, top.values[:, k - 1] - top.values[:, k]
    )


def chain_logits(x, proj, gate, chunk: int | None = None) -> torch.Tensor:
    """Router logits ``gate(gelu(proj x))``, optionally as independent row chunks."""
    parts = [x] if chunk is None else list(x.split(chunk))
    return torch.cat([F.linear(F.gelu(F.linear(p, proj)).float(), gate.float()) for p in parts])


def _dense(r: ops.Routing, experts: int) -> torch.Tensor:
    d = torch.zeros(r.indices.shape[0], experts, dtype=torch.float32, device=r.indices.device)
    return d.scatter_(1, r.indices, r.weights.float())


def arm_stats(roll: ops.Routing, other: ops.Routing, experts: int) -> dict:
    t = roll.indices.shape[0]
    mr = torch.zeros(t, experts, dtype=torch.bool, device=roll.indices.device)
    mo = torch.zeros_like(mr)
    mr.scatter_(1, roll.indices, True)
    mo.scatter_(1, other.indices, True)
    changed = (mr & ~mo).sum(-1)
    dw = (_dense(other, experts) - _dense(roll, experts)).abs()
    return {
        "rows_set_flip": (changed > 0).float().mean().item(),
        "rows_slot_flip": (roll.indices != other.indices).any(-1).float().mean().item(),
        "experts_changed_per_row": changed.float().mean().item(),
        "weight_l1_mean": dw.sum(-1).mean().item(),
        "weight_max_abs": dw.max().item(),
        "weights_identical_to_rollout": bool(torch.equal(dw, torch.zeros_like(dw))),
    }


def margin_bins(roll: ops.Routing, recompute: ops.Routing) -> list[dict]:
    """Recompute flip rate per rollout-margin bin (margin = key_k - key_{k+1})."""
    flip = (roll.indices.sort(-1).values != recompute.indices.sort(-1).values).any(-1)
    m = roll.margin
    assert m is not None
    lo = [None, *MARGIN_EDGES]
    hi = [*MARGIN_EDGES, None]
    rows = []
    for a, b in zip(lo, hi):
        if a is None:
            sel = m == 0
            label = "==0"
        else:
            sel = (m > a) & ((m <= b) if b is not None else torch.ones_like(m, dtype=torch.bool))
            label = f"({a:g},{b:g}]" if b is not None else f">{a:g}"
        n = int(sel.sum())
        rows.append(
            {"bin": label, "rows": n, "flip_rate": flip[sel].float().mean().item() if n else None}
        )
    return rows


class ExpertBank:
    """Small synthetic expert weights to measure the output effect of a routing change."""

    def __init__(self, rows: int, hidden: int, ffn: int, device: str, seed: int):
        g = torch.Generator().manual_seed(seed)
        bf = torch.bfloat16
        self.x = torch.randn(rows, hidden, generator=g).to(bf).to(device)
        self.fc1 = (torch.randn(E, hidden, ffn, generator=g) / hidden**0.5).to(bf).to(device)
        self.fc2 = (torch.randn(E, ffn, hidden, generator=g) / ffn**0.5).to(bf).to(device)
        self.rows = rows

    def out(self, r: ops.Routing) -> torch.Tensor:
        sub = ops.Routing(r.weights[: self.rows], r.indices[: self.rows], r.logits[: self.rows])
        return ops.combine(ops.expert_mlp(self.x, self.fc1, self.fc2, sub), sub.weights)


def scenario(
    roll: ops.Routing,
    l_train: torch.Tensor,
    b_train: torch.Tensor,
    bank: ExpertBank | None,
    *,
    bins: bool = False,
) -> dict:
    """Both training routings of one rollout/training pair, with their statistics."""
    recompute = ops.route_from_logits(l_train, b_train, K)
    replay = ops.route_replay(l_train, roll.indices)
    out: dict = {
        "recompute": arm_stats(roll, recompute, E),
        "replay": arm_stats(roll, replay, E),
    }
    if bank is not None:
        ref = bank.out(roll)
        for name, r in (("recompute", recompute), ("replay", replay)):
            y = bank.out(r)
            out[name]["output_rel_l2"] = A.rel_l2(y, ref)
            out[name]["output_rows_changed"] = (y != ref).any(-1).float().mean().item()
    if bins:
        out["margin_bins"] = margin_bins(roll, recompute)
    return out


# ----------------------------------------------------------------------------- scenarios


def noise_like(logits: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return logits + sigma * torch.randn(logits.shape, generator=g).to(logits.device)


def perturbation_scenarios(
    logits: torch.Tensor, bias: torch.Tensor, bank: ExpertBank | None
) -> dict:
    roll = ops.route_from_logits(logits, bias, K)
    assert roll.margin is not None
    out: dict = {"tokens": logits.shape[0]}
    out["margin_quantiles"] = {
        q: torch.quantile(
            roll.margin.double(), torch.tensor(q, dtype=torch.float64, device=logits.device)
        ).item()
        for q in (0.0, 0.001, 0.01, 0.1, 0.5)
    }
    out["logit_noise"] = {
        f"{s:g}": scenario(roll, noise_like(logits, s, 7), bias, bank, bins=s in (1e-4, 1e-2))
        for s in SIGMAS
    }
    g = torch.Generator().manual_seed(11)
    direction = (torch.rand(bias.shape, generator=g) * 2 - 1).to(bias.device)
    out["bias_update"] = {
        f"{d:g}": scenario(roll, logits, bias + d * direction, bank) for d in DELTAS
    }
    return out


def gemm_gap_scenario(x, proj, gate, bias, bank: ExpertBank | None, chunk: int) -> dict:
    """Real kernel gap: one big batch (training) vs small row chunks (rollout)."""
    l_big = chain_logits(x, proj, gate)
    l_small = chain_logits(x, proj, gate, chunk)
    roll = ops.route_from_logits(l_small, bias, K)
    res = scenario(roll, l_big, bias, bank, bins=True)
    res["logits"] = A.drift(l_big, l_small)
    res["chunk_rows"] = chunk
    return res


def strict_vs_torch_scenario(x, proj, gate, bias, bank: ExpertBank | None) -> dict | str:
    if not x.is_cuda:
        return "skipped: needs CUDA"
    try:
        from rl_engine.models.vidu_s3.moe import _RouterFn

        _, ids, logits_strict, _ = _RouterFn.apply(x, proj, gate, bias, K, None)
    except Exception as exc:  # no CUDA extension in this build
        return f"skipped: {type(exc).__name__}"
    roll = ops.route_from_logits(logits_strict, bias, K)
    res = scenario(roll, chain_logits(x, proj, gate), bias, bank, bins=True)
    res["logits"] = A.drift(chain_logits(x, proj, gate), logits_strict)
    return res


def tie_order_scenario(tokens: int, device: str, bank: ExpertBank | None) -> dict:
    """Exact ties at the k boundary: torch.topk order (rollout) vs stable lower-id order."""
    g = torch.Generator().manual_seed(77)
    logits = (torch.randn(tokens, E, generator=g) * 2).to(device)
    bias = torch.zeros(E, device=device)
    for row in range(tokens):
        tied = torch.randperm(E, generator=g)[:5].to(device)
        logits[row, tied] = logits[row].topk(K).values[-1]
    roll = topk_routing(logits, bias, K)
    res = scenario(roll, logits, bias, bank)
    res["rows_with_boundary_tie"] = tokens
    return res


def near_tie_grid(tokens: int, device: str) -> dict:
    """Rows with planted k-boundary gap ``g`` (logit units) vs logit noise ``sigma``."""
    gen = torch.Generator().manual_seed(5)
    out: dict = {}
    for gap in GAPS:
        base = (torch.rand(tokens, E, generator=gen) * 0.5 - 1.0).to(device)  # others < 0.5
        order = torch.stack([torch.randperm(E, generator=gen)[: K + 1] for _ in range(tokens)]).to(
            device
        )
        top = 4.0 + 0.5 * torch.arange(K - 1, device=device, dtype=torch.float32)
        base.scatter_(1, order[:, : K - 1], top.expand(tokens, K - 1).contiguous())
        base.scatter_(1, order[:, K - 1 : K], torch.full((tokens, 1), 1.0, device=device))
        base.scatter_(1, order[:, K : K + 1], torch.full((tokens, 1), 1.0 - gap, device=device))
        bias = torch.zeros(E, device=device)
        roll = ops.route_from_logits(base, bias, K)
        assert roll.margin is not None
        row = {"mean_margin": roll.margin.double().mean().item()}
        for s in SIGMAS:
            rc = ops.route_from_logits(noise_like(base, s, 3), bias, K)
            flip = (roll.indices.sort(-1).values != rc.indices.sort(-1).values).any(-1)
            row[f"sigma={s:g}"] = flip.float().mean().item()
        out[f"gap={gap:g}"] = row
    return out


# ----------------------------------------------------------------------------- measurement


def real_inputs(checkpoint: str | None, device: str):
    if not checkpoint or not device.startswith("cuda"):
        return None
    from benchmarks.vidu_s3._moe_common import checkpoint_root, real_moe_inputs

    root = checkpoint_root(checkpoint)
    if root is None:
        return None
    x, w = real_moe_inputs(root, device=device)
    return (
        x,
        w["x_mlp.router.proj.weight"],
        w["x_mlp.router.gate.weight"],
        w["x_mlp.router.expert_bias"],
    )


def measure(args, real) -> dict:
    dev = args.device
    quick = args.quick
    tokens = 1024 if quick else 8192
    hidden = 256 if quick else 1024
    bank = ExpertBank(64 if quick else 256, 64 if quick else 128, 32 if quick else 64, dev, seed=3)
    g = torch.Generator().manual_seed(5)
    proj = (torch.randn(hidden, hidden, generator=g) / hidden**0.5).bfloat16().to(dev)
    gate = (torch.randn(E, hidden, generator=g) / hidden**0.5).bfloat16().to(dev)
    bias = (torch.randn(E, generator=g) * 0.01).to(dev)
    x = torch.randn(tokens, hidden, generator=g).bfloat16().to(dev)
    chunk = 32 if quick else 64
    logits = chain_logits(x, proj, gate) * 4.0  # spread the sigmoid scores like trained gates
    syn = perturbation_scenarios(logits, bias, bank)
    syn["cublas_batch_shape"] = gemm_gap_scenario(x, proj, gate, bias, bank, chunk)
    syn["strict_vs_torch"] = strict_vs_torch_scenario(x, proj, gate, bias, bank)
    syn["tie_order"] = tie_order_scenario(256 if quick else 2048, dev, bank)
    syn["near_tie_grid"] = near_tie_grid(512 if quick else 4096, dev)
    res: dict = {
        "geometry": {"experts": E, "top_k": K, "tokens": tokens, "hidden": hidden},
        "synthetic": syn,
    }
    if real is None:
        res["real_block1"] = "skipped: no checkpoint (or no CUDA)"
        return res
    xr, rp, rg, rb = real
    sub = perturbation_scenarios(chain_logits(xr, rp, rg), rb, None)
    sub["cublas_batch_shape"] = gemm_gap_scenario(xr, rp, rg, rb, None, 64)
    sub["strict_vs_torch"] = strict_vs_torch_scenario(xr, rp, rg, rb, None)
    sub["source"] = (
        "golden Avatar-Pro blocks 0-1 on released weights, random latents; statistics only"
    )
    res["real_block1"] = sub
    return res


def tables(res: dict) -> str:
    lines = []
    for arm in ("synthetic", "real_block1"):
        sec = res[arm]
        if isinstance(sec, str):
            lines.append(f"[{arm}] {sec}")
            continue
        rows = []
        for fam in ("logit_noise", "bias_update"):
            for k, v in sec[fam].items():
                rows.append(
                    [
                        fam,
                        k,
                        v["recompute"]["rows_set_flip"],
                        v["recompute"]["experts_changed_per_row"],
                        v["replay"]["rows_set_flip"],
                        v["replay"]["weight_l1_mean"],
                    ]
                )
        for fam in ("cublas_batch_shape", "strict_vs_torch", "tie_order"):
            v = sec.get(fam)
            if isinstance(v, dict):
                rows.append(
                    [
                        fam,
                        "-",
                        v["recompute"]["rows_set_flip"],
                        v["recompute"]["experts_changed_per_row"],
                        v["replay"]["rows_set_flip"],
                        v["replay"]["weight_l1_mean"],
                    ]
                )
        lines.append(
            f"\n### {arm}\n"
            + A.md_table(
                [
                    "scenario",
                    "level",
                    "recompute set-flip rows",
                    "recompute experts/row",
                    "replay set-flip rows",
                    "replay |dw|_1",
                ],
                rows,
            )
        )
    return "\n".join(lines)


def main() -> int:
    ap = A.base_parser(__doc__)
    ap.add_argument("--checkpoint", default=None, help="Vidu S3 weights root (avatar-pro/...)")
    args = ap.parse_args()
    real = real_inputs(args.checkpoint or os.environ.get("VIDU_S3_CHECKPOINT"), args.device)
    return A.run(
        48,
        "abl_moe_routing_replay",
        lambda: measure(args, real),
        args=args,
        not_claimed=NOT_CLAIMED,
        tables=tables,
    )


if __name__ == "__main__":
    raise SystemExit(main())
