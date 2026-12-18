# SPDX-License-Identifier: Apache-2.0
"""FSDP2 deterministic reduction for a looped model (INK-35 reduce-scatter, INK-21 visit fold).

torchrun --nproc-per-node 8 -m pytest -q tests/distributed/dp/test_inkling2_fsdp.py
"""

import os

import pytest
import torch
import torch.distributed as dist
from torch import nn

from rl_engine.distributed.algorithms.inkling2_ep import fixed_tree_fold
from rl_engine.distributed.algorithms.inkling2_fsdp import (
    install_deterministic_training,
    public_report,
)

D = 256
LAYERS = 4
CORE = range(1, 3)
PASSES = 3

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "0")) not in (1, 2, 4, 8),
    reason="run under torchrun with 1/2/4/8 CUDA GPUs",
)


class Query(nn.Module):
    """Like Inkling's ResidualQuery: no inputs, returns its parameter (own FSDP unit)."""

    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(D) * 0.1)

    def forward(self):
        # as Miles does: FSDP2 frees the unsharded storage when this forward returns
        return self.query.clone()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = Query()
        self.proj = nn.Linear(D, D)
        self.out = nn.Linear(D, D, bias=False)
        # like Inkling's message controllers: used on passes 1 and 2 only
        self.ctrl = nn.Linear(D, D, bias=False)

    def forward(self, x, message=False):
        if message:
            x = x + self.ctrl(x)
        x = x * self.q().to(x.dtype)
        return x + self.out(torch.tanh(self.proj(x)))


class Looped(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({str(i): Block() for i in range(LAYERS)})
        self.core = CORE
        self.num_passes = PASSES

    def forward(self, x):
        h = self.layers["0"](x)
        for p in range(PASSES):
            for i in CORE:
                h = self.layers[str(i)](h, message=p > 0)
        return self.layers[str(LAYERS - 1)](h)


def _setup():
    if not dist.is_initialized():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    return dist.get_rank(), dist.get_world_size()


def _build():
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.manual_seed(0)
    model = Looped().cuda()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.layers.values():
        fully_shard(block.q, mp_policy=mp)
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    for module in model.modules():
        if hasattr(module, "set_force_sum_reduction_for_comms"):
            module.set_force_sum_reduction_for_comms(True)
    return model


def _inputs(rank, micro):
    g = torch.Generator(device="cuda").manual_seed(1000 * rank + micro)
    return torch.randn(64, D, device="cuda", generator=g), torch.randn(
        64, D, device="cuda", generator=g
    )


def _train(pieces, *, steps=2, micro=2, collective="auto", order="backward"):
    rank, _ = _setup()
    model = _build()
    report = install_deterministic_training(
        [model], pieces=pieces, collective=collective, visit_order=order
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    grads = None
    for _ in range(steps):
        for m in range(micro):
            x, w = _inputs(rank, m)
            (model(x).float() * w).sum().backward()
        grads = {
            n: p.grad.full_tensor().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        opt.step()
        opt.zero_grad()
    params = {n: p.full_tensor().clone() for n, p in model.named_parameters()}
    return params, grads, public_report(report)


def _equal(a, b):
    return [n for n in a if not torch.equal(a[n], b[n])]


@pytest.mark.parametrize("collective", ["auto", "all_to_all"])
def test_two_runs_bitwise_equal(collective):
    pieces = ("reduce_scatter", "shared_grad")
    p1, g1, r1 = _train(pieces, collective=collective)
    p2, g2, _ = _train(pieces, collective=collective)
    assert not _equal(p1, p2) and not _equal(g1, g2)
    live = r1["shared_grad_live"][0]
    assert live["unflushed"] == 0 and live["folds"] > 0
    assert r1["reduce_scatter"]["calls"] or dist.get_world_size() == 1


def test_ipc_and_all_to_all_give_the_same_bits():
    from rl_engine.distributed.algorithms.inkling2_fsdp import _ipc_available

    _setup()
    if not _ipc_available() or dist.get_world_size() == 1:
        pytest.skip("needs rl_engine._C deterministic collectives and 2+ ranks")
    a, _, ra = _train(("reduce_scatter",), collective="ipc")
    b, _, rb = _train(("reduce_scatter",), collective="all_to_all")
    assert ra["reduce_scatter"]["paths"] == ["ipc"]
    assert rb["reduce_scatter"]["paths"] == ["all_to_all"]
    assert not _equal(a, b)


def _reference_grads(world, order):
    """Untied per-visit replica: per rank, FP32 fold of the visit grads (in ``order``),
    then the fixed tree over ranks divided by the DP size (FSDP2's post-division);
    micro-batches summed in arrival order."""
    torch.manual_seed(0)
    model = Looped().cuda()
    blocks = dict(model.layers.items())

    def bf16_copies(block):
        return {
            n: t.detach().to(torch.bfloat16).clone().requires_grad_(True)
            for n, t in block.named_parameters()
        }

    copies = {(i, p): bf16_copies(blocks[str(i)]) for i in CORE for p in range(PASSES)}
    outer = {k: bf16_copies(blocks[k]) for k in ("0", str(LAYERS - 1))}

    def block(params, x, message=False):
        if message:
            x = x + torch.nn.functional.linear(x, params["ctrl.weight"])
        x = x * params["q.query"].to(x.dtype)
        h = torch.nn.functional.linear(x, params["proj.weight"], params["proj.bias"])
        return x + torch.nn.functional.linear(torch.tanh(h), params["out.weight"])

    visits = list(range(PASSES)) if order == "forward" else list(reversed(range(PASSES)))
    totals = {}
    for m in range(2):
        per_rank = []
        for r in range(world):
            x, w = _inputs(r, m)
            h = block(outer["0"], x.to(torch.bfloat16))
            for p in range(PASSES):
                for i in CORE:
                    h = block(copies[(i, p)], h, message=p > 0)
            out = block(outer[str(LAYERS - 1)], h)
            keys = [(k, n) for k, d in (*copies.items(), *outer.items()) for n in d]
            leaves = [t for d in (*copies.values(), *outer.values()) for t in d.values()]
            loss = (out.float() * w).sum()
            grads = dict(zip(keys, torch.autograd.grad(loss, leaves, allow_unused=True)))
            local = {}
            for i in CORE:
                for n in copies[(i, 0)]:
                    folded = torch.zeros_like(copies[(i, 0)][n], dtype=torch.float32)
                    for p in visits:
                        if grads[((i, p), n)] is not None:  # ctrl: no grad on pass 0
                            folded = folded + grads[((i, p), n)].float()
                    local[f"layers.{i}.{n}"] = folded
            for k, d in outer.items():
                for n in d:
                    if grads[(k, n)] is not None:
                        local[f"layers.{k}.{n}"] = grads[(k, n)].float()
            per_rank.append(local)
        for name in per_rank[0]:
            # FSDP2 sums (forced SUM) and then divides by the DP size; exact for 2/4/8
            reduced = fixed_tree_fold(torch.stack([g[name] for g in per_rank])) / world
            totals[name] = reduced if name not in totals else totals[name] + reduced
    return totals


@pytest.mark.parametrize("order", ["forward", "backward"])
def test_visit_fold_matches_reference(order):
    """INK-21: per rank fold the 3 visit grads in FP32 (visit order), then tree over ranks."""
    _, world = _setup()
    _, grads, report = _train(
        ("reduce_scatter", "shared_grad"), steps=1, collective="all_to_all", order=order
    )
    live = report["shared_grad_live"][0]
    assert live["folds"] == live["params"] * 2 and live["unflushed"] == 0
    # proj/out/q: 3 visits; ctrl: passes 1 and 2 only (x 2 layers x 2 micro-batches)
    assert live["visit_histogram"] == {"2": 4, "3": 4 * 2 * 2}
    reference = _reference_grads(world, order)
    mismatched = [n for n in reference if not torch.equal(grads[n], reference[n])]
    assert not mismatched, mismatched


def test_default_sums_visits_in_bf16():
    """Without the fold, the 3 visits are summed by autograd in BF16: the grads differ."""
    _, world = _setup()
    _, native, _ = _train(("reduce_scatter",), steps=1, collective="all_to_all")
    reference = _reference_grads(world, "forward")
    core = [n for n in reference if n.startswith(("layers.1.", "layers.2."))]
    assert any(not torch.equal(native[n], reference[n]) for n in core)
    outer = [n for n in reference if n not in core]
    assert all(torch.equal(native[n], reference[n]) for n in outer)
