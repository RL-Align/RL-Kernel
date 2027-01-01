# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3 token-refiner blocks, node by node (RFC #420 ``token_refiner_block``).

The text stream is refined by two plain pre-norm blocks and a final RMSNorm before it is
scattered into the packed sequence. A refiner block is the transformer block minus AdaLN,
minus RoPE and with plain (ungated) residual adds::

    h = h + attn(norm1(h))          attn: q/k/v -> per-head RMSNorm -> full attention -> o_proj
    h = h + ff(norm2(h))            ff:   gate_up -> SwiGLU -> down

The block is a fixed graph of 14 nodes (``NODES``, the vocabulary pinned by
``fingerprint.REFINER_NODES``) over the same operators the transformer block binds, so
every qualified row is reused and the only arithmetic owned by this row is the two plain
BF16 residual adds. Each node runs three ways, as in ``h3_block``: provider (diffusers op
sequence), candidate (RL-Kernel bindings, chained and isolated) and an FP32 golden, and
names the RFC row that owns it with its binding status (``row`` / ``interim`` /
``reference``; see ``h3_block``). The report carries repeat and batch-row bitwise checks,
agreement with the provider, error against the golden, and the first drifting node.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import torch

from rl_engine.models.minimax_h3 import fingerprint as fp
from rl_engine.reference.minimax_h3 import block as gold
from rl_engine.validation.models import h3_block as hb
from rl_engine.validation.models import h3_provider as prov

HIDDEN = hb.HIDDEN
PREFIX = "token_refiner.refiner_blocks"
FINAL_NORM = "token_refiner.final_norm.weight"
Binding = hb.Binding
Node = hb.Node


def _norm_node(name: str, source: str, weight: str) -> Node:
    return Node(
        name=name,
        inputs=(source,),
        binding=Binding("h3_rmsnorm", "row", "H3RMSNormCudaOp.forward"),
        candidate=lambda ops, ctx, x: ops.norm(x, hb._w(ctx, weight)),
        provider=lambda ctx, x: prov.provider_head_rmsnorm(x, hb._w(ctx, weight)),
        golden=lambda ctx, x: gold.golden_rmsnorm(x, hb._w(ctx, weight)),
        provider_bitwise_isolated=True,
    )


def _residual_node(name: str, residual: str, sublayer: str) -> Node:
    """Plain residual add: one BF16 add per element, owned by this row."""

    return Node(
        name=name,
        inputs=(residual, sublayer),
        binding=Binding("token_refiner_block", "row", "torch.add (BF16 elementwise)"),
        candidate=lambda ops, ctx, r, y: r + y,
        provider=lambda ctx, r, y: r + y,
        golden=lambda ctx, r, y: r.float() + y.float(),
        provider_bitwise_isolated=True,
    )


# Every other node is the transformer block's own: the refiner's ``ctx["prefix"]`` selects the
# weights, and without RoPE the attention reads the normalised heads.
_BLOCK = {node.name: node for node in hb.NODES}
NODES: list[Node] = [
    _norm_node("norm1", "hidden", "norm1.weight"),
    *(_BLOCK[name] for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm")),
    replace(_BLOCK["attention"], inputs=("q_norm", "k_norm", "v_proj")),
    _BLOCK["o_proj"],
    _residual_node("residual_attn", "hidden", "o_proj"),
    _norm_node("norm2", "residual_attn", "norm2.weight"),
    *(_BLOCK[name] for name in ("ffn_gate_up", "swiglu", "ffn_down")),
    _residual_node("residual_mlp", "residual_attn", "ffn_down"),
]
NODE_NAMES = tuple(node.name for node in NODES)
OUTPUT = NODES[-1].name
PARAM_LEAVES = tuple(n for n in hb.PARAM_LEAVES if not n.startswith("adaln_proj."))


def make_refiner_context(
    weights: dict[str, torch.Tensor], *, block: int, tokens: int, seed: int = 0, batch: int = 1
) -> dict[str, Any]:
    """Weights of refiner ``block`` and a seeded BF16 text-stream input ``(batch, tokens, 5376)``.

    Batch row 0 is the same tensor at every ``batch``; further rows get their own seeds.
    """

    rows = []
    for b in range(batch):
        gen = torch.Generator(device="cpu").manual_seed(seed if b == 0 else seed * 1009 + b)
        rows.append(torch.randn(1, tokens, HIDDEN, generator=gen))
    hidden = torch.cat(rows).to(torch.bfloat16).cuda()
    return {
        "weights": weights,
        "prefix": f"{PREFIX}.{block}",
        "block": block,
        "hidden": hidden,
        "tokens": tokens,
    }


def run_graph(mode: str, ctx: dict[str, Any], ops: hb.CandidateOps | None = None) -> dict[str, Any]:
    """Every node's output for one refiner block ("candidate", "provider" or "golden")."""

    return hb.run_graph(mode, ctx, ops, NODES)


def run_isolated(
    ctx: dict[str, Any], ops: hb.CandidateOps, provider: dict[str, Any]
) -> dict[str, Any]:
    """Each candidate node fed the provider's inputs to that node (forward only)."""

    return hb.run_isolated(ctx, ops, provider, NODES)


def run_refiner(
    mode: str,
    weights: dict[str, torch.Tensor],
    hidden: torch.Tensor,
    ops: hb.CandidateOps | None = None,
    *,
    num_blocks: int = 2,
    observer_factory: Callable[[int], Callable[[str], None]] | None = None,
    on_block: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """The whole text refiner: ``num_blocks`` blocks then the final RMSNorm."""

    h = hidden
    for block in range(num_blocks):
        ctx = {"weights": weights, "prefix": f"{PREFIX}.{block}", "hidden": h}
        if observer_factory is not None:
            ctx["node_observer"] = observer_factory(block)
        h = run_graph(mode, ctx, ops)[OUTPUT]
        if on_block is not None:
            on_block(block, h)
    weight = weights[FINAL_NORM]
    if mode == "candidate":
        assert ops is not None
        return ops.norm(h, weight)
    if mode == "provider":
        return prov.provider_head_rmsnorm(h, weight)
    return gold.golden_rmsnorm(h, weight)


def run_refiner_case(
    weights: dict[str, torch.Tensor],
    *,
    block: int = 0,
    tokens: int = 257,
    seed: int = 0,
    ops: hb.CandidateOps | None = None,
) -> dict[str, Any]:
    """Forward replay of one refiner block: per-node agreement, invariance, accuracy, drift."""

    ops = ops or hb.CandidateOps(device=hb._weights_device(weights))
    ctx = make_refiner_context(weights, block=block, tokens=tokens, seed=seed, batch=1)
    ctx2 = make_refiner_context(weights, block=block, tokens=tokens, seed=seed, batch=2)
    runs = hb.forward_runs(ctx, ctx2, ops, NODES)
    report: dict[str, Any] = {
        "block": block,
        "tokens": tokens,
        "seed": seed,
        "backends": ops.backends(),
        "nodes": [],
    }
    bound = hb.bindings(ops, NODES)
    firsts: dict[str, str | None] = dict.fromkeys(hb.FIRST_DRIFTS)
    for node in NODES:
        hb.add_node_entry(report, firsts, *hb.node_entry(node, bound[node.name], runs))
    report.update(firsts)
    report["output"] = hb.output_errors(runs, OUTPUT)
    return report


def graph_matches_fingerprint() -> bool:
    """The node vocabulary and owners equal ``fingerprint.REFINER_NODES``."""

    return [(n.name, n.binding.rfc_row) for n in NODES] == [
        (name, row) for name, row in fp.REFINER_NODES
    ]
