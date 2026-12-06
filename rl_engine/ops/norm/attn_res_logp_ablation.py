# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ablation harness of the Kimi-K3.1 ``AttnRes -> norm -> LM head -> logp`` chain (item 51).

Every row of ``rl_engine.contracts.diagnostics.k31_attnres_logp`` compares a *train* run (one
full packed batch, autograd on) with a *rollout* run (no grad, decode/prefill slices of 1/7/64
tokens, cycled) of the same tokens. The report of a row holds, per tensor (``out``, ``x``,
``logits``, ``logp`` and the gradients ``d_prefix`` / ``d_block`` / ``d_norm_weight``):
``max_abs`` and the fraction of elements whose bit patterns differ, plus the first divergent
token and the first divergent operator boundary.

Gradient columns compare the gradients of the row's train configuration with those of its
rollout configuration, both differentiated on the full batch (rollout itself has no grad).
The parameter gradient ``d_norm_weight`` sums over tokens, so it is only compared between
runs with the same token set and order (A rows, C2).
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from rl_engine.contracts.diagnostics.k31_attnres_logp import (
    ABLATION_ROWS,
    BOUNDARIES,
    ROLLOUT_CHUNKS,
    AblationRow,
)
from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.ops.norm.attn_res_logp_chain import ChainConfig, chain_forward

__all__ = [
    "bit_diff",
    "make_problem",
    "run_ablation",
    "run_row",
    "run_rollout",
    "run_train",
]

GRADS = ("d_prefix", "d_block", "d_norm_weight")


def make_problem(
    tokens: int,
    k: int,
    hidden: int,
    vocab: int,
    *,
    eps: float = 1e-5,
    seed: int = 0,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Deterministic random replay inputs (pinned-config scales)."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    return {
        "prefix": rnd(tokens, hidden).to(dtype),
        "block": rnd(tokens, k, hidden).to(dtype),
        "targets": torch.randint(0, vocab, (tokens,), device=device, generator=gen),
        "coef": rnd(tokens),
        "params": {
            "mix_nw": 1.0 + 0.2 * rnd(hidden),
            "mix_pw": rnd(hidden),
            "norm_weight": (1.0 + 0.2 * rnd(hidden)).to(dtype),
            "lm_head": (0.02 * rnd(vocab, hidden)).to(dtype),
        },
        "contract": AttnResContract(hidden=hidden, eps=eps),
        "eps_norm": eps,
    }


def _sub(prob, index) -> dict[str, Any]:
    """The tokens ``index`` (slice or LongTensor) of a problem, contiguous."""
    return {
        **prob,
        "prefix": prob["prefix"][index].contiguous(),
        "block": prob["block"][index].contiguous(),
        "targets": prob["targets"][index].contiguous(),
        "coef": prob["coef"][index].contiguous(),
    }


def _forward(cfg: ChainConfig, prob, prefix, block):
    return chain_forward(
        cfg,
        prob["params"],
        prefix,
        block,
        prob["targets"],
        contract=prob["contract"],
        eps_norm=prob["eps_norm"],
    )


def run_train(
    cfg: ChainConfig, prob, *, keep_logits: bool = True, grad: bool = True
) -> dict[str, Optional[torch.Tensor]]:
    """One full batch; ``loss = sum(coef * logp)`` and its gradients when ``grad``."""
    prefix = prob["prefix"].detach().clone().requires_grad_(grad)
    block = prob["block"].detach().clone().requires_grad_(grad)
    params = dict(prob["params"])
    norm_w = params["norm_weight"].detach().clone().requires_grad_(grad)
    params["norm_weight"] = norm_w
    with torch.set_grad_enabled(grad):
        res = chain_forward(
            cfg,
            params,
            prefix,
            block,
            prob["targets"],
            contract=prob["contract"],
            eps_norm=prob["eps_norm"],
        )
        if grad:
            (res.logp * prob["coef"]).sum().backward()
    out = {
        "out": None if res.out is None else res.out.detach(),
        "x": res.x.detach(),
        "logits": res.logits.detach() if keep_logits and res.logits is not None else None,
        "logp": res.logp.detach(),
        "d_prefix": prefix.grad if grad else None,
        "d_block": block.grad if grad else None,
        "d_norm_weight": norm_w.grad if grad else None,
    }
    return out


def run_rollout(
    cfg: ChainConfig, prob, chunks=ROLLOUT_CHUNKS, *, keep_logits: bool = True
) -> dict[str, Optional[torch.Tensor]]:
    """No-grad rollout over slices of ``chunks`` tokens (cycled), results concatenated."""
    tokens = prob["prefix"].shape[0]
    parts: dict[str, list] = {n: [] for n in BOUNDARIES}
    start, step = 0, 0
    with torch.no_grad():
        while start < tokens:
            n = chunks[step % len(chunks)]
            sub = _sub(prob, slice(start, min(start + n, tokens)))
            res = _forward(cfg, sub, sub["prefix"], sub["block"])
            for name in BOUNDARIES:
                value = getattr(res, name)
                parts[name].append(None if value is None else value)
            start += n
            step += 1
    out: dict[str, Optional[torch.Tensor]] = {}
    for name in BOUNDARIES:
        ok = all(p is not None for p in parts[name]) and (name != "logits" or keep_logits)
        out[name] = torch.cat(parts[name]) if ok else None
    return out


def bit_diff(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """``max_abs`` and the fraction of elements with different bit patterns."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(
            f"cannot compare {tuple(a.shape)}/{a.dtype} with {tuple(b.shape)}/{b.dtype}"
        )
    width = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    ne = a.contiguous().view(width) != b.contiguous().view(width)
    return {
        "max_abs": float((a.double() - b.double()).abs().max().item()) if a.numel() else 0.0,
        "mismatch": float(ne.double().mean().item()) if a.numel() else 0.0,
    }


def _first_token(a: torch.Tensor, b: torch.Tensor) -> Optional[int]:
    width = {2: torch.int16, 4: torch.int32}[a.element_size()]
    ne = (a.contiguous().view(width) != b.contiguous().view(width)).reshape(a.shape[0], -1)
    bad = ne.any(dim=1)
    idx = torch.nonzero(bad)
    return int(idx[0].item()) if idx.numel() else None


def _compare(a: dict, b: dict, names, *, per_token: bool = True) -> dict[str, Any]:
    tensors, first_tokens = {}, {}
    for name in names:
        if a.get(name) is None or b.get(name) is None:
            continue
        tensors[name] = bit_diff(a[name], b[name])
        if per_token and name in BOUNDARIES + ("d_prefix", "d_block"):
            first_tokens[name] = _first_token(a[name], b[name])
    first_boundary = next((n for n in BOUNDARIES if first_tokens.get(n) is not None), None)
    return {
        "tensors": tensors,
        "first_divergent_token": first_tokens,
        "first_divergent_boundary": first_boundary,
        "bitwise": all(d["mismatch"] == 0.0 for d in tensors.values()),
    }


def _row_cfg(kwargs) -> ChainConfig:
    return ChainConfig(**kwargs)


def _invariance(row: AblationRow, cfg: ChainConfig, prob, ref: dict) -> dict[str, Any]:
    """C0 / C1 / C2: variants of the strict train run that must stay bitwise equal to it."""
    tokens = prob["prefix"].shape[0]
    variants: dict[str, dict] = {}
    if row.kind == "batch":
        for chunks in ((1,), (7,), (64,), (256,), ROLLOUT_CHUNKS):
            variants["rollout_" + "-".join(map(str, chunks))] = run_rollout(cfg, prob, chunks)
        for n in (1, 7, 64, min(512, tokens)):
            sub = _sub(prob, slice(0, n))
            r = run_train(cfg, sub)
            variants[f"train_first{n}"] = (
                r,
                {
                    k: (None if v is None else v[:n])
                    for k, v in ref.items()
                    if k in BOUNDARIES + GRADS[:2]
                },
            )
    elif row.kind == "packing":
        gen = torch.Generator(device=prob["prefix"].device).manual_seed(11)
        perm = torch.randperm(tokens, device=prob["prefix"].device, generator=gen)
        inv = torch.argsort(perm)
        r = run_train(cfg, _sub(prob, perm))
        variants["permuted"] = {
            k: (None if v is None else v[inv]) for k, v in r.items() if k in BOUNDARIES + GRADS[:2]
        }
        pad = 37  # position shift: the same tokens behind unrelated ones
        junk = make_problem(
            pad,
            prob["block"].shape[1],
            prob["prefix"].shape[1],
            prob["params"]["lm_head"].shape[0],
            seed=99,
            dtype=prob["prefix"].dtype,
        )
        packed = {
            **prob,
            "prefix": torch.cat((junk["prefix"], prob["prefix"])),
            "block": torch.cat((junk["block"], prob["block"])),
            "targets": torch.cat((junk["targets"], prob["targets"])),
            "coef": torch.cat((junk["coef"], prob["coef"])),
        }
        r = run_train(cfg, packed)
        variants["shifted+37"] = {
            k: (None if v is None else v[pad:]) for k, v in r.items() if k in BOUNDARIES + GRADS[:2]
        }
    else:  # rerun
        for i in range(3):
            variants[f"run{i + 2}"] = run_train(cfg, prob)
    per_variant = {}
    for name, var in variants.items():
        var, base = var if isinstance(var, tuple) else (var, ref)
        names = BOUNDARIES + GRADS if row.kind == "rerun" else BOUNDARIES + GRADS[:2]
        per_variant[name] = _compare(var, base, names)
    worst: dict[str, dict] = {}
    for rep in per_variant.values():
        for tname, d in rep["tensors"].items():
            w = worst.setdefault(tname, {"max_abs": 0.0, "mismatch": 0.0})
            w["max_abs"] = max(w["max_abs"], d["max_abs"])
            w["mismatch"] = max(w["mismatch"], d["mismatch"])
    return {
        "tensors": worst,
        "variants": per_variant,
        "first_divergent_token": {},
        "first_divergent_boundary": (
            next(
                (n for n in BOUNDARIES if any(not v["bitwise"] for v in per_variant.values())), None
            )
            if not all(v["bitwise"] for v in per_variant.values())
            else None
        ),
        "bitwise": all(v["bitwise"] for v in per_variant.values()),
    }


def run_row(row: AblationRow, prob, *, reference: Optional[dict] = None) -> dict[str, Any]:
    """Run one ablation row and return its report (see the module docstring)."""
    train_cfg = _row_cfg(row.train_kwargs())
    rollout_cfg = _row_cfg(row.rollout_kwargs())
    if row.kind != "train_vs_rollout":
        ref = run_train(train_cfg, prob)
        rep = _invariance(row, train_cfg, prob, ref)
    else:
        train = run_train(train_cfg, prob)
        rollout = run_rollout(rollout_cfg, prob)
        rep = _compare(train, rollout, BOUNDARIES)
        # gradients: both configurations differentiated on the full batch
        if rollout_cfg == train_cfg:
            other = train
        else:
            other = run_train(rollout_cfg, prob, keep_logits=False)
        g = _compare(train, other, GRADS)
        rep["tensors"].update(g["tensors"])
        rep["grad_first_divergent_token"] = g["first_divergent_token"]
        rep["bitwise"] = rep["bitwise"] and g["bitwise"]
        del train, rollout, other
    rep.update(row=row.row_id, axis=row.axis_id, label=row.label, expect=row.expect)
    rep["passed"] = (
        rep["bitwise"]
        if row.expect == "bitwise"
        else (not rep["bitwise"]) if row.expect == "drift" else True
    )
    return rep


def run_ablation(prob, rows=ABLATION_ROWS, *, log=None) -> dict[str, dict]:
    """All rows (one at a time, fixed replay). ``log`` is an optional ``print``-like callable."""
    results = {}
    for row in rows:
        results[row.row_id] = run_row(row, prob)
        torch.cuda.empty_cache()
        if log:
            log(f"{row.row_id}: bitwise={results[row.row_id]['bitwise']}")
    return results
