# SPDX-License-Identifier: Apache-2.0
"""Worker for ``test_strict_triton_ptxas.py``: strict-op outputs and gradients.

Runs every INK-56 strict Triton op (forward and backward, every float input a
leaf, so query / norm-weight / gate-weight gradients are covered too) on fixed
inputs and saves the results. The test runs it in two fresh processes with
empty Triton caches, one per ptxas, and compares the files bit for bit.

    python _strict_ops_ptxas_worker.py out.pt
"""

from __future__ import annotations

import sys

import torch

from rl_engine.models.inkling2.attn_res_mix import block_attention_residual_multi_strict
from rl_engine.models.inkling2.expert_merge import (
    merge_expert_rows_strict,
    update_block_residual_strict,
)
from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message_rmsnorm_strict,
    blend_cross_pass_message_strict,
)
from rl_engine.models.inkling2.norm_clip import (
    QK_THRESHOLD,
    REL_THRESHOLD,
    inkling_l2_clip_strict,
    inkling_rmsnorm_tree_strict,
)
from rl_engine.models.inkling2.relative_bias import project_relative_logits_strict
from rl_engine.models.inkling2.sink_gate import apply_attention_sink_gate_strict

H, HEADS, KV_HEADS, HEAD_DIM, D_REL, EXTENT = 2304, 24, 8, 128, 16, 1024
TOKENS = (333, 4096)
BF16 = torch.bfloat16


class _Rand:
    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, *shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, generator=self.g) * scale).to(dtype).cuda()


def _attn_res(nsrc: int, nq: int, norm: bool):
    def run(*a):
        srcs, add = a[:nsrc], a[nsrc]
        qs, ws = a[nsrc + 1 : nsrc + 1 + nq], a[nsrc + 1 + nq :]
        outs = block_attention_residual_multi_strict(
            srcs[:-1],
            srcs[-1],
            list(qs),
            partial_addend=add,
            rmsnorm=norm,
            rmsnorm_weights=list(ws) if norm else None,
        )
        return torch.stack(outs, dim=1)

    return run


def cases(tokens: int):
    """(name, fn, inputs, grad_out)."""
    r = _Rand(1000 + tokens)
    for nsrc, nq, norm in ((1, 1, False), (5, 1, False), (5, 1, True), (5, 3, True), (9, 4, False)):
        srcs = [r(tokens, H, dtype=BF16, scale=1 + i) for i in range(nsrc)]
        qs = [r(H) for _ in range(nq)]
        ws = [1 + 0.1 * r(H) for _ in range(nq)] if norm else []
        yield (
            f"attn_res src{nsrc} q{nq} norm{int(norm)}",
            _attn_res(nsrc, nq, norm),
            (*srcs, r(tokens, H, dtype=BF16), *qs, *ws),
            r(tokens, nq, H, dtype=BF16),
        )
    dest, msg = r(tokens, H), r(tokens, H, scale=3.0)
    gate = (r(64, 2 * H, scale=0.02), r(H, 64, scale=0.1), r(H, 64, scale=0.1))
    yield (
        "message_gate",
        lambda d, m, a, b, c: blend_cross_pass_message_strict(d, m, GateWeights(a, b, c)),
        (dest, msg, *gate),
        r(tokens, H),
    )
    yield (
        "message_gate + rmsnorm",
        lambda d, m, a, b, c, w: blend_cross_pass_message_rmsnorm_strict(
            d, m, GateWeights(a, b, c), w
        ),
        (dest, msg, *gate, 1 + 0.1 * r(H)),
        r(tokens, H, dtype=BF16),
    )
    yield (
        "rmsnorm_tree",
        lambda x, w: inkling_rmsnorm_tree_strict(x, w),
        (r(tokens, H, dtype=BF16, scale=3.0), 1 + 0.1 * r(H)),
        r(tokens, H, dtype=BF16),
    )
    yield (
        "sink_gate",
        apply_attention_sink_gate_strict,
        (
            r(tokens, HEADS, HEAD_DIM, dtype=BF16),
            r(tokens, HEADS, scale=4.0),
            r(tokens, HEADS, dtype=BF16),
            r(tokens, HEADS * HEAD_DIM, dtype=BF16),
        ),
        r(tokens, HEADS, HEAD_DIM),
    )
    rel, rel_w = r(tokens, HEADS, D_REL, dtype=BF16), r(D_REL, EXTENT)
    rel_grad = r(tokens, HEADS, EXTENT, dtype=BF16)
    yield ("relative exact", project_relative_logits_strict, (rel, rel_w), rel_grad)
    yield (
        "relative mma",
        lambda a, b: project_relative_logits_strict(a, b, exact=False),
        (rel, rel_w),
        rel_grad,
    )
    pos = torch.cat([torch.arange(tokens // 3), torch.arange(tokens - tokens // 3) + 8000]).cuda()
    for name, heads, dim, thr, full in (
        ("q_clip full", HEADS, HEAD_DIM, QK_THRESHOLD, True),
        ("k_clip", KV_HEADS, HEAD_DIM, QK_THRESHOLD, False),
        ("rel_clip full", HEADS, D_REL, REL_THRESHOLD, True),
    ):

        def clip(x, *s, _thr=thr, _p=pos if full else None):
            return inkling_l2_clip_strict(
                x, threshold=_thr, scale=s[0] if s else None, positions=_p
            )

        x = r(tokens, heads, dim, dtype=BF16, scale=3 * thr / dim**0.5)
        scale = (1 + 0.1 * r(heads, dim),) if full else ()
        yield (name, clip, (x, *scale), r(tokens, heads, dim, dtype=BF16))
    rows = r(tokens * 8, H, dtype=BF16)
    perm = torch.randperm(tokens * 8, generator=r.g).view(tokens, 8).cuda()
    yield (
        "merge_expert_rows",
        lambda a, w: merge_expert_rows_strict(a, perm, route_weights=w, validate_permutation=False),
        (rows, torch.rand(tokens, 8, generator=r.g).cuda()),
        r(tokens, H, dtype=BF16),
    )
    yield (
        "update_block_residual",
        lambda a, b, c: update_block_residual_strict(a, b, c, block_boundary=False),
        tuple(r(tokens, H, dtype=BF16) for _ in range(3)),
        r(tokens, H, dtype=BF16),
    )


def main() -> None:
    results = {}
    for tokens in TOKENS:
        for name, fn, inputs, grad_out in cases(tokens):
            leaves = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
            y = fn(*leaves)
            grads = torch.autograd.grad(
                y, [t for t in leaves if t.requires_grad], grad_out.to(y.dtype), allow_unused=True
            )
            results[f"{name} T{tokens}"] = [y.detach().cpu()] + [
                torch.empty(0) if g is None else g.cpu() for g in grads
            ]
    torch.save(results, sys.argv[1])


if __name__ == "__main__":
    main()
