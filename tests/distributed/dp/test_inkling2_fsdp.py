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
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4, 8),
    reason="run under torchrun with 2/4/8 CUDA GPUs",
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(D, D)
        self.out = nn.Linear(D, D, bias=False)

    def forward(self, x):
        return x + self.out(torch.tanh(self.proj(x)))


class Looped(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({str(i): Block() for i in range(LAYERS)})
        self.core = CORE
        self.num_passes = PASSES

    def forward(self, x):
        h = self.layers["0"](x)
        for _ in range(PASSES):
            for i in CORE:
                h = self.layers[str(i)](h)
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


def _train(pieces, *, steps=2, micro=2, collective="auto", order="forward"):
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
        grads = {n: p.grad.full_tensor().clone() for n, p in model.named_parameters()}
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
    assert live["partial_folds"] == 0 and live["folds"] > 0
    assert r1["reduce_scatter"]["calls"]


def test_ipc_and_all_to_all_give_the_same_bits():
    from rl_engine.distributed.algorithms.inkling2_fsdp import _ipc_available

    if not _ipc_available():
        pytest.skip("rl_engine._C deterministic collectives not built")
    a, _, ra = _train(("reduce_scatter",), collective="ipc")
    b, _, rb = _train(("reduce_scatter",), collective="all_to_all")
    assert ra["reduce_scatter"]["paths"] == ["ipc"]
    assert rb["reduce_scatter"]["paths"] == ["all_to_all"]
    assert not _equal(a, b)


def test_backward_order_fold_is_transparent():
    """order=backward is FSDP2's own accumulation: the hooks must not change a bit."""
    native, gn, _ = _train(())
    hooked, gh, report = _train(("shared_grad",), order="backward")
    assert report["shared_grad_live"][0]["folds"] > 0
    assert not _equal(gn, gh) and not _equal(native, hooked)


def _reference_grads(world):
    """Per-visit grads from an untied replica, tree-reduced over ranks, folded v0, v1, v2."""
    torch.manual_seed(0)
    model = Looped().cuda()
    blocks = {k: b for k, b in model.layers.items()}
    copies = {
        (i, p): {
            n: t.detach().to(torch.bfloat16).clone().requires_grad_(True)
            for n, t in blocks[str(i)].named_parameters()
        }
        for i in CORE
        for p in range(PASSES)
    }
    outer = {
        k: {
            n: t.detach().to(torch.bfloat16).clone().requires_grad_(True)
            for n, t in blocks[k].named_parameters()
        }
        for k in ("0", str(LAYERS - 1))
    }

    def block(params, x):
        h = torch.nn.functional.linear(x, params["proj.weight"], params["proj.bias"])
        return x + torch.nn.functional.linear(torch.tanh(h), params["out.weight"])

    totals = {}
    for m in range(2):
        per_rank = []
        for r in range(world):
            x, w = _inputs(r, m)
            h = block(outer["0"], x.to(torch.bfloat16))
            for p in range(PASSES):
                for i in CORE:
                    h = block(copies[(i, p)], h)
            out = block(outer[str(LAYERS - 1)], h)
            leaves = [t for d in (*copies.values(), *outer.values()) for t in d.values()]
            grads = torch.autograd.grad((out.float() * w).sum(), leaves)
            per_rank.append([g.float() for g in grads])
        reduced = [fixed_tree_fold(torch.stack(gs)) for gs in zip(*per_rank)]
        keys = [(k, n) for k, d in (*copies.items(), *outer.items()) for n in d]
        by_key = dict(zip(keys, reduced))
        for i in CORE:
            for n in copies[(i, 0)]:
                folded = torch.zeros_like(by_key[((i, 0), n)])
                for p in range(PASSES):
                    folded = folded + by_key[((i, p), n)]
                name = f"layers.{i}.{n}"
                totals[name] = folded if name not in totals else totals[name] + folded
        for k, d in outer.items():
            for n in d:
                name = f"layers.{k}.{n}"
                g = by_key[(k, n)]
                totals[name] = g if name not in totals else totals[name] + g
    return totals


def test_forward_visit_fold_matches_reference():
    """INK-21: folded = ((s_v0 + s_v1) + s_v2) per micro-batch, s_v = tree over ranks."""
    _, world = _setup()
    _, grads, _ = _train(("reduce_scatter", "shared_grad"), steps=1, collective="all_to_all")
    reference = _reference_grads(world)
    mismatched = [n for n in reference if not torch.equal(grads[n], reference[n])]
    assert not mismatched, mismatched
