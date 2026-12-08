# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Router / R3 ablation matrix of the reduced Kimi-K3.1 MoE layer (RFC #924 item 48).

``compare`` reports two separate groups for a pair of runs:

* routing divergence: tokens whose expert *set* differs, tokens whose slot *order* differs, the
  largest gate-weight difference, and the 16th/17th key gap of the flipped tokens;
* numeric drift: max_abs and the mismatch fraction of the MoE output, logp and dX.

plus the first divergent token and the first divergent boundary, in pipeline order
(``BOUNDARIES``). ``ablation_rows`` runs the rows A0..A6 / C0..C2
(``docs/contracts/moe_r3_ablation.md``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.ops.moe.k31_moe_layer import ROUTED, K31ReducedMoE, Run, cutoff_gap, native_slot_perm

BOUNDARIES = (
    "router_logits",
    "router_ids_set",
    "router_ids_order",
    "gate_weights",
    "expert_out",
    "combine",
    "logp",
    "dx",
)
DECODE_BATCHES = (1, 8, 64)


def _bits(t: Tensor) -> Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _dense(w: Tensor, ids: Tensor) -> Tensor:
    return torch.zeros(w.shape[0], ROUTED + 2, device=w.device).scatter_(1, ids.long(), w)


def take(run: Run, n: int) -> Run:
    """First ``n`` tokens of a run."""
    return Run(
        run.logits[:n],
        run.ids[:n],
        run.weights[:n],
        run.ex_ids[:n],
        run.ex_hash[:n],
        run.out[:n],
        run.logp[:n],
        None if run.dx is None else run.dx[:n],
    )


def index_run(run: Run, idx: Tensor) -> Run:
    """Tokens ``idx`` of a run (``dx`` is indexed too when it covers every token)."""
    dx = None if run.dx is None else run.dx[idx]
    return Run(
        run.logits[idx],
        run.ids[idx],
        run.weights[idx],
        run.ex_ids[idx],
        run.ex_hash[idx],
        run.out[idx],
        run.logp[idx],
        dx,
    )


def compare(ref: Run, got: Run, bias: Tensor) -> dict:
    """Routing divergence and numeric drift of ``got`` against ``ref`` (same tokens)."""
    n = min(ref.logits.shape[0], got.logits.shape[0])
    ref, got = take(ref, n), take(got, n)
    set_diff = ref.ids.sort(1).values.ne(got.ids.sort(1).values).any(1)
    order_diff = ref.ids.ne(got.ids).any(1)
    wd = (_dense(ref.weights, ref.ids) - _dense(got.weights, got.ids)).abs()
    same = ~set_diff
    tok = {
        "router_logits": _bits(ref.logits).ne(_bits(got.logits)).any(1),
        "router_ids_set": set_diff,
        "router_ids_order": order_diff,
        "gate_weights": wd.gt(0).any(1) | _bits(ref.weights).ne(_bits(got.weights)).any(1),
        "expert_out": (
            ref.ex_ids.ne(got.ex_ids).any(1) | ref.ex_hash.ne(got.ex_hash).any(1)
            if ref.ex_hash.numel() and got.ex_hash.numel()
            else torch.zeros_like(set_diff)
        ),
        "combine": _bits(ref.out).ne(_bits(got.out)).any(1),
        "logp": _bits(ref.logp).ne(_bits(got.logp)),
    }
    out_ne = _bits(ref.out).ne(_bits(got.out))
    logp_ne = tok["logp"]
    r = {
        "tokens": n,
        "routing": {
            "set_diff_frac": set_diff.float().mean().item(),
            "order_diff_frac": order_diff.float().mean().item(),
            "order_diff_same_set_frac": (order_diff & same).float().mean().item(),
            "max_gate_weight_diff": wd.max().item(),
            "max_gate_weight_diff_same_set": wd[same].max().item() if same.any() else 0.0,
            "logit_token_mismatch_frac": tok["router_logits"].float().mean().item(),
            "max_logit_diff": (ref.logits - got.logits).abs().max().item(),
        },
        "drift": {
            "out_max_abs": (ref.out.float() - got.out.float()).abs().max().item(),
            "out_mismatch_frac": out_ne.float().mean().item(),
            "out_token_mismatch_frac": tok["combine"].float().mean().item(),
            "logp_max_abs": (ref.logp - got.logp).abs().max().item(),
            "logp_mismatch_frac": logp_ne.float().mean().item(),
            "logp_max_abs_same_set": (
                (ref.logp - got.logp).abs()[same].max().item() if same.any() else 0.0
            ),
            "logp_mismatch_frac_same_set": (
                logp_ne[same].float().mean().item() if same.any() else 0.0
            ),
        },
    }
    if ref.dx is not None and got.dx is not None:
        m = min(ref.dx.shape[0], got.dx.shape[0])
        dne = _bits(ref.dx[:m]).ne(_bits(got.dx[:m]))
        tok["dx"] = dne.any(1)
        r["drift"]["dx_tokens"] = m
        r["drift"]["dx_max_abs"] = (ref.dx[:m] - got.dx[:m]).abs().max().item()
        r["drift"]["dx_mismatch_frac"] = dne.float().mean().item()
    # first divergent token / boundary (pipeline order)
    first_b, first_t, per_b = None, None, {}
    for b in BOUNDARIES:
        if b not in tok:
            continue
        idx = tok[b].nonzero().flatten()
        per_b[b] = {"tokens": int(idx.numel()), "first_token": int(idx[0]) if idx.numel() else -1}
        if idx.numel() and first_b is None:
            first_b = b
    firsts = [v["first_token"] for v in per_b.values() if v["first_token"] >= 0]
    first_t = min(firsts) if firsts else -1
    r["first_divergent_boundary"] = first_b or "none"
    r["first_divergent_token"] = first_t
    r["boundaries"] = per_b
    gap = cutoff_gap(ref.logits, bias)
    r["cutoff_gap"] = {
        "all_min": gap.min().item(),
        "flipped_tokens": int(set_diff.sum()),
        "flipped_min": gap[set_diff].min().item() if set_diff.any() else None,
        "flipped_median": gap[set_diff].median().item() if set_diff.any() else None,
        "flipped_max": gap[set_diff].max().item() if set_diff.any() else None,
    }
    r["_gap_all"] = gap.cpu().numpy()
    r["_gap_flipped"] = gap[set_diff].cpu().numpy()
    r["bitwise_zero"] = first_b is None
    return r


def decode_sizes(tokens: int, quick: bool) -> dict[int, int]:
    """Tokens covered by each decode batch size (batch 1 is one launch chain per token)."""
    if quick:
        return {1: min(32, tokens), 8: min(128, tokens), 64: min(tokens, 256)}
    return {1: min(512, tokens), 8: min(2048, tokens), 64: tokens}


def ablation_rows(
    model: K31ReducedMoE,
    tokens: int = 8192,
    quick: bool = False,
    seed: int = 1,
    native_only: bool = False,
    suffix: str = "",
):
    """Run every row; returns ``{row: {"desc", "cases": {label: compare-dict}}}``.

    ``native_only`` runs just A1 and A2 (``suffix`` is appended to their names): used to repeat
    them on a gate whose keys are packed more densely (more 16/17 near-ties).
    """
    x, t = model.make_tokens(tokens, seed=seed)
    bias = model.bias
    sizes = decode_sizes(tokens, quick)
    n_bwd = min(tokens, 64 if quick else 1024)
    rows: dict[str, dict] = {}

    def add(row, desc, label, res):
        rows.setdefault(row, {"desc": desc, "cases": {}})["cases"][label] = res

    train = {}  # packed training runs, (router) -> Run
    routers = ("native",) if native_only else ("strict", "native")
    for router in routers:
        train[router] = model.forward(x, t, router=router, grad=True, hash_rows=True)
    rollout = {}  # (router, b) -> chunked rollout run over the first sizes[b] tokens
    routers = ("native",) if native_only else ("strict", "native")
    for router in routers:
        for b, n in sizes.items():
            rollout[router, b] = model.forward_chunked(
                x[:n], t[:n], b, router=router, grad_tokens=n_bwd, hash_rows=True
            )

    # A0 / A1: train vs decode, strict / native router, R3 off
    for row, router, desc in (
        ("A0", "strict", "strict router + strict experts, R3 off: train vs decode"),
        ("A1", "native", "native router (cuBLAS + topk unsorted), R3 off: train vs decode"),
    ):
        if router not in routers:
            continue
        for b in sizes:
            add(row + suffix, desc, f"decode{b}", compare(rollout[router, b], train[router], bias))

    # A2 / A3: R3 on (train replays the rollout ids; weights come from the train logits)
    for row, router, desc in (
        ("A2", "native", "native router, R3 on: train replays decode ids"),
        ("A3", "strict", "strict router, R3 on vs off (train, replayed vs recomputed)"),
    ):
        if router not in routers:
            continue
        for b, n in sizes.items():
            replay = train[router].ids.clone()
            replay[:n] = rollout[router, b].ids
            r3 = model.forward(x, t, router=router, replay_ids=replay, grad=True, hash_rows=True)
            if row == "A2":
                res = compare(rollout[router, b], r3, bias)
            else:
                res = compare(train[router], take(r3, n), bias)
            add(row + suffix, desc, f"decode{b}", res)

    if native_only:
        return rows
    ref = train["strict"]
    # A4: combine order
    for order in ("expert_id", "ep_rank", "ep_rank_bf16"):
        got = model.forward(x, t, order=order, grad=True, hash_rows=True)
        add("A4", "combine order: slot vs expert-id / EP-rank", order, compare(ref, got, bias))
    # A5: MXFP8 activation quant on vs off (BF16 reference experts, same batch)
    bf = model.forward(x, t, expert="bf16", quant=False, grad=True, hash_rows=True)
    bq = model.forward(x, t, expert="bf16", quant=True, grad=True, hash_rows=True)
    add("A5", "MXFP8 act quant on vs BF16 (reference experts)", "quant", compare(bf, bq, bias))
    # A6: slot order of the same top-16 set (native unsorted order vs rank-sorted)
    perm = native_slot_perm(ref.logits, bias, ref.ids)
    got = model.forward(x, t, slot_perm=perm, grad=True, hash_rows=True)
    add(
        "A6",
        "slot order: rank-sorted vs native unsorted, same set",
        "unsorted",
        compare(ref, got, bias),
    )
    # C0 / C1 / C2 controls (strict)
    for b in (7, 1000, 4096):
        got = model.forward_chunked(x, t, b, grad_tokens=tokens, hash_rows=True)
        add(
            "C0",
            "batch invariance: strict train vs other batch sizes",
            f"batch{b}",
            compare(ref, got, bias),
        )
    g = torch.Generator(device=x.device).manual_seed(seed + 7)
    p = torch.randperm(tokens, generator=g, device=x.device)
    run = model.forward(x[p], t[p], grad=True, hash_rows=True)
    inv = torch.empty_like(p)
    inv[p] = torch.arange(tokens, device=x.device)
    add("C1", "token reorder inside the batch", "permuted", compare(ref, index_run(run, inv), bias))
    again = model.forward(x, t, grad=True, hash_rows=True)
    add("C2", "run to run", "repeat", compare(ref, again, bias))
    return rows
