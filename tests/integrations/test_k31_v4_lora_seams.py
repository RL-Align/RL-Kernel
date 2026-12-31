# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 LoRA seams with nonzero ``B``: trainer (Miles order, full K) == rollout (SGLang
buffers, TP shards), bitwise.

* routed experts: the trainer's strict MoE (``strict_full._expert_weights`` / ``_expert_lora`` from
  Miles' frozen MXFP4 grouped linears and grouped adapters) vs the rollout seam
  (``full_seams._moe_experts_forward`` on two TP ranks: MXFP4 byte shards, pre-scaled shared-outer
  LoRA buffers, per-slot tree of the down partials and of the down adapter's ``A act``);
* dense adapters: ``full_seams.strict_forward_with_base`` for a two-slice column host, a
  ``reduce_first`` row host (MLA ``o_proj``, MLP ``down_proj``) and a ``per_rank`` row host (KDA
  ``o_proj``) on two TP ranks, against Miles' formulas for those hosts.

The det-GEMM is replaced by a CPU K-tree with the kernel's structure (32-wide FP32 leaves, BF16
midpoint nodes), so a rank's K shard is a subtree, as on the GPU; SiTU by a CPU formula. Each
part has a sabotaged run (a wrong scale, a wrong row order) that must break the equality.
"""

from __future__ import annotations

import sys
import threading
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

LEAF = 32
SCALE = 2.0  # Miles' K3.1 recipe: alpha 64 / rank 32


def _tree_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    assert k % LEAF == 0
    prod = x.float().unsqueeze(1) * w.float().unsqueeze(0)
    leaves = prod.view(m, w.shape[0], k // LEAF, LEAF).sum(-1).to(torch.bfloat16)

    def node(lo: int, hi: int) -> torch.Tensor:
        if hi - lo == 1:
            return leaves[:, :, lo]
        mid = (lo + hi) // 2
        return (node(lo, mid).float() + node(mid, hi).float()).to(torch.bfloat16)

    return node(0, k // LEAF)


def _situ(gu: torch.Tensor, beta: float, linear_beta: float, live=None) -> torch.Tensor:
    g, u = gu.float().chunk(2, dim=-1)
    return (g * torch.sigmoid(beta * g) * (u + 1.0 / linear_beta)).to(torch.bfloat16)


class _Exchange:
    """Two threads standing in for two TP ranks: ``tp_tree_all_reduce`` = the fixed tree."""

    def __init__(self, world: int = 2):
        self.world = world
        self.slots: list[torch.Tensor | None] = [None] * world
        self.barrier = threading.Barrier(world)
        self.local = threading.local()

    def reduce(self, partial: torch.Tensor, group) -> torch.Tensor:
        rank = self.local.rank
        self.slots[rank] = partial.clone()
        self.barrier.wait()
        out = sm.fixed_tree(list(self.slots))  # type: ignore[arg-type]
        self.barrier.wait()
        return out.view(partial.shape)

    def sum_in_place(self, x: torch.Tensor, group=None) -> None:
        """``dist.all_reduce`` over the threads."""
        rank = self.local.rank
        self.slots[rank] = x.clone()
        self.barrier.wait()
        total = sum(self.slots[1:], self.slots[0])  # type: ignore[arg-type]
        self.barrier.wait()
        x.copy_(total)

    def coord(self):
        return types.SimpleNamespace(world_size=self.world, rank_in_group=self.local.rank,
                                     device_group="tp")  # fmt: skip

    def run(self, fn):
        results: list = [None] * self.world
        errors: list = []

        def body(rank):
            self.local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]
        return results


@pytest.fixture
def env(monkeypatch):
    ex = _Exchange()
    monkeypatch.setattr(sm, "det_tree_linear", _tree_linear)
    monkeypatch.setattr(sm, "situ", _situ)
    monkeypatch.setattr(sm, "tp_tree_all_reduce", ex.reduce)
    dist = types.ModuleType("sglang.srt.distributed")
    dist.get_tp_group = ex.coord
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.LoRABatchLayout = types.SimpleNamespace(TP_GLOBAL="tp_global")
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed", dist)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", rc)
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams

    monkeypatch.setattr(full_seams, "_on", lambda seam: True)
    monkeypatch.setattr(full_seams, "_bump", lambda seam: None)
    return ex, full_seams


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _rand(g, *shape, s=0.5):
    return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)


# ---------------------------------------------------------------------------- routed experts
LAT, INTER, E, TOPK, T, R = 64, 128, 4, 2, 6, 32
TP = 2
IR = INTER // TP


def _mxfp4_rows(g, rows: int, cols: int) -> torch.Tensor:
    packed = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.uint8)
    scale = torch.randint(122, 129, (rows, cols // 32), generator=g, dtype=torch.uint8)
    return torch.cat([packed, scale], dim=1)  # Miles' [packed | E8M0] row layout


def _moe_case(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    fc1 = {f"weight{i}": _mxfp4_rows(g, 2 * INTER, LAT) for i in range(E)}
    fc2 = {f"weight{i}": _mxfp4_rows(g, LAT, INTER) for i in range(E)}
    lora = {
        "w1_A": _rand(g, R, LAT), "w3_A": _rand(g, R, LAT),
        "w1_B": _rand(g, E, INTER, R, s=0.2), "w3_B": _rand(g, E, INTER, R, s=0.2),
        "w2_A": _rand(g, E, R, INTER), "w2_B": _rand(g, LAT, R, s=0.2),
    }  # fmt: skip
    x = _rand(g, T, LAT, s=1.0)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(T)])
    w = torch.rand(T, TOPK, generator=g)
    has_lora = torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.bool)  # token 3: a base request
    return fc1, fc2, lora, x, ids, w, has_lora


def _miles_experts(fc1, fc2, lora):
    ctx = types.SimpleNamespace(lora=types.SimpleNamespace(scale=SCALE, dropout=0.0))
    return types.SimpleNamespace(
        training=False,
        linear_fc1=types.SimpleNamespace(**fc1),
        linear_fc2=types.SimpleNamespace(**fc2),
        lora_fc1_adapter=types.SimpleNamespace(
            context=ctx, **{k: lora[k] for k in ("w1_A", "w3_A", "w1_B", "w3_B")}
        ),
        lora_fc2_adapter=types.SimpleNamespace(context=ctx, w2_A=lora["w2_A"], w2_B=lora["w2_B"]),
    )  # fmt: skip


def _trainer_comb(fc1, fc2, lora, x, ids, w, has_lora):
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full

    experts = _miles_experts(fc1, fc2, lora)
    out = x.new_zeros((T, TOPK, LAT))
    for e, tok, slot in sm.expert_plan(ids, 0, E):
        w1, w3, w2 = strict_full._expert_weights(experts, e)
        for t, j in zip(tok.tolist(), slot.tolist()):
            ad = strict_full._expert_lora(experts, e) if has_lora[t] else None
            out[t, j] = sm.expert_mlp(
                x[t : t + 1], w1, w3, w2, sm.SITU_BETA, sm.SITU_LINEAR_BETA, ad
            )[0]
    return sm.combine_slots(out, w)


def _sglang_experts(full_seams, fc1, fc2, lora, rank: int, has_lora):
    half_l, half_i = LAT // 2, INTER // 2
    rows = list(range(rank * IR, (rank + 1) * IR)) + list(
        range(INTER + rank * IR, INTER + (rank + 1) * IR)
    )
    w13 = torch.stack([fc1[f"weight{e}"][rows] for e in range(E)])
    kb = slice(rank * IR // 2, (rank + 1) * IR // 2)
    ks = slice(half_i + rank * IR // 32, half_i + (rank + 1) * IR // 32)
    w2 = torch.stack([fc2[f"weight{e}"] for e in range(E)])
    raw = (w13[..., :half_l].contiguous(), w13[..., half_l:].contiguous(),
           w2[..., kb].contiguous(), w2[..., ks].contiguous())  # fmt: skip
    ir = slice(rank * IR, (rank + 1) * IR)
    zeros_like_slot = lambda t: torch.zeros_like(t)  # noqa: E731 - slot 1: a rank-0 adapter
    gu_a = torch.cat([lora["w1_A"], lora["w3_A"]]).unsqueeze(0)
    gu_b = torch.cat([lora["w1_B"][:, ir], lora["w3_B"][:, ir]], dim=1) * SCALE  # pre-scaled
    d_a = lora["w2_A"][:, :, ir].contiguous()
    d_b = (lora["w2_B"] * SCALE).unsqueeze(0)
    stack = lambda t: torch.stack([t, zeros_like_slot(t)])  # noqa: E731
    mapping = torch.where(has_lora, 0, 1)
    bi = types.SimpleNamespace(
        moe_lora_info=types.SimpleNamespace(token_lora_mapping=mapping),
        lora_ranks=torch.tensor([R, 0]),
        scalings=torch.tensor([SCALE, 0.0]),
    )
    base = types.SimpleNamespace(_rlk_mxfp4_raw=raw, _rlk_mxfp4_fp=full_seams._fingerprint(raw))
    return types.SimpleNamespace(
        base_layer=base, set_lora=True,
        gate_up_lora_a_weights=stack(gu_a), gate_up_lora_b_weights=stack(gu_b),
        down_lora_a_weights=stack(d_a), down_lora_b_weights=stack(d_b),
        lora_backend=types.SimpleNamespace(get_batch_info=lambda layout=None: bi),
    )  # fmt: skip


def _rollout_comb(env, case):
    ex, full_seams = env
    fc1, fc2, lora, x, ids, w, has_lora = case
    topk = types.SimpleNamespace(topk_ids=ids.to(torch.int32), topk_weights=w)

    def rank_fn(rank):
        experts = _sglang_experts(full_seams, fc1, fc2, lora, rank, has_lora)
        fwd = full_seams._moe_experts_forward(None, experts, lambda *a, **k: pytest.fail("native"))
        return fwd(x, topk)

    return ex.run(rank_fn)


def test_routed_expert_lora_trainer_equals_rollout_tp2(env):
    case = _moe_case()
    want = _trainer_comb(*case)
    got = _rollout_comb(env, case)
    # B is nonzero: the adapters move the output, so the equality is not the step-0 one
    no_lora = _trainer_comb(*case[:-1], torch.zeros(T, dtype=torch.bool))
    assert not torch.equal(want, no_lora)
    for out in got:
        assert torch.equal(_bits(out), _bits(want))


def test_routed_expert_lora_sabotage_is_caught(env, monkeypatch):
    _, full_seams = env
    native = full_seams._group_lora

    def unscaled_b(experts, slot, scale, e):  # forgets that SGLang pre-scales the MoE B buffers
        lora = native(experts, slot, scale, e)
        lora.b1, lora.b3 = lora.b1 * scale, lora.b3 * scale
        return lora

    monkeypatch.setattr(full_seams, "_group_lora", unscaled_b)
    case = _moe_case()
    want = _trainer_comb(*case)
    got = _rollout_comb(env, case)
    assert not torch.equal(_bits(got[0]), _bits(want))


# ----------------------------------------------------------------------------- dense adapters
H, N, K = 64, 96, 512  # K: 8 canonical slices of two 32-wide leaves


def _dense_backend():
    # three requests: adapter 0, a base request (rank-0 slot 1), adapter 0
    bi = types.SimpleNamespace(
        num_segments=3, seg_indptr=torch.tensor([0, 3, 5, 6]),
        weight_indices=torch.tensor([0, 1, 0]),
        lora_ranks=torch.tensor([R, 0]), scalings=torch.tensor([SCALE, 0.0]), permutation=None,
    )  # fmt: skip
    return types.SimpleNamespace(get_batch_info=lambda layout=None: bi)


ROWS = torch.tensor([0, 1, 2, 5])  # the adapter-0 tokens


def test_column_two_slice_lora_matches_miles_split_fc1(env):
    _, full_seams = env
    g = torch.Generator().manual_seed(1)
    x, wt = _rand(g, T, H, s=1.0), _rand(g, 2 * N, H)
    a_g, a_u, b_g, b_u = (
        _rand(g, R, H),
        _rand(g, R, H),
        _rand(g, N, R, s=0.2),
        _rand(g, N, R, s=0.2),
    )
    lora_a = torch.stack([torch.cat([a_g, a_u]), torch.zeros(2 * R, H, dtype=torch.bfloat16)])
    lora_b = torch.stack([torch.cat([b_g, b_u]), torch.zeros(2 * N, R, dtype=torch.bfloat16)])
    layer = types.SimpleNamespace(base_layer=types.SimpleNamespace())
    got = full_seams.strict_forward_with_base(
        _dense_backend(), layer, x, lambda: sm.strict_linear(x, wt), lora_a, lora_b, (0, N, 2 * N)
    )
    # Miles LoRASplitFC1: one A GEMM over [A_g; A_u], a B per branch, torch.add(alpha=s)
    base = sm.strict_linear(x, wt)
    joint = sm.strict_linear(x[ROWS], torch.cat([a_g, a_u]))
    d = torch.cat([sm.strict_linear(joint[:, :R].contiguous(), b_g),
                   sm.strict_linear(joint[:, R:].contiguous(), b_u)], dim=-1)  # fmt: skip
    want = base.clone()
    want[ROWS] = torch.add(base[ROWS], d, alpha=SCALE)
    assert torch.equal(_bits(got), _bits(want))
    assert not torch.equal(want, base)


def _row_case(seed: int = 2):
    g = torch.Generator().manual_seed(seed)
    x, wt = _rand(g, T, K, s=1.0), _rand(g, H, K)
    a, b = _rand(g, R, K), _rand(g, H, R, s=0.2)
    return x, wt, a, b


def _row_rollout(env, mode: str, case):
    ex, full_seams = env
    x, wt, a, b = case
    k = K // TP

    def rank_fn(rank):
        ks = slice(rank * k, (rank + 1) * k)
        xr, wr = x[:, ks].contiguous(), wt[:, ks].contiguous()
        lora_a = torch.stack([a[:, ks].contiguous(), torch.zeros(R, k, dtype=torch.bfloat16)])
        lora_b = torch.stack([b, torch.zeros_like(b)])
        layer = types.SimpleNamespace(
            base_layer=types.SimpleNamespace(
                input_is_parallel=True, _rlk_row_mode=mode, tp_group=ex.coord(), weight=wr
            )
        )
        out = full_seams.strict_forward_with_base(
            _dense_backend(), layer, xr, lambda: sm.strict_linear(xr, wr), lora_a, lora_b, (0, H)
        )
        return ex.reduce(out, "tp")  # the layer boundary's (strict) all-reduce

    return ex.run(rank_fn)


def _partials(x, w):
    k = K // TP
    return [sm.strict_linear(x[:, r * k : (r + 1) * k].contiguous(),
                             w[:, r * k : (r + 1) * k].contiguous())
            for r in range(TP)]  # fmt: skip


def test_row_reduce_first_lora_matches_miles_lora_linear(env, monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.full_seams import (
        ROW_REDUCE_FIRST,
    )

    case = x, wt, a, b = _row_case()
    # Miles LoRALinear ROW on the strict TE row seam: tree(base), tree(A x), B, torch.add
    base = sm.fixed_tree(_partials(x, wt))
    down = sm.fixed_tree(_partials(x[ROWS], a))
    want = base.clone()
    want[ROWS] = torch.add(base[ROWS], sm.strict_linear(down, b), alpha=SCALE)
    for got in _row_rollout(env, ROW_REDUCE_FIRST, case):
        assert torch.equal(_bits(got), _bits(want))
    # the layer boundary: every rank has the sum already, so nothing is added up again
    ex, fs = env
    coord = types.SimpleNamespace(world_size=TP, device_group="tp", all_reduce=None)
    ps = types.ModuleType("parallel_state")
    ps.get_tp_group = lambda: coord
    monkeypatch.setattr(sys.modules["sglang.srt.distributed"], "parallel_state", ps, raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))  # the patch's guard
    monkeypatch.setattr(sm, "fixed_tree", sm.fixed_tree_reference)
    assert fs._install_tp_reduce() == 1
    real, calls = ex.reduce, []
    monkeypatch.setattr(sm, "tp_tree_all_reduce", lambda x, g: calls.append(1) or real(x, g))
    for change, reduces in ((lambda t: t, 0), (lambda t: t + 0, TP)):  # an op drops the shortcut
        inner = 2 * TP  # the base and the adapter's down projection
        monkeypatch.setattr(ex, "reduce", lambda x, g: coord.all_reduce(change(x)))
        calls.clear()
        for got in _row_rollout(env, ROW_REDUCE_FIRST, case):
            assert torch.equal(_bits(got), _bits(want))
        assert len(calls) == inner + reduces
    monkeypatch.setattr(ex, "reduce", real)
    # sabotage: the other order (SGLang's native one) must not pass for this host
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.full_seams import (
        ROW_PER_RANK,
    )

    assert not torch.equal(_bits(_row_rollout(env, ROW_PER_RANK, case)[0]), _bits(want))


def _miles_unreduced_row(case, tp: int, *, per_rank: bool = False):
    """The KDA ``o_proj`` output of a trainer at TP ``tp``: the strict per-slice partial of every
    rank, then the reduce. ``per_rank``: Miles' own order, ``bf16(base_r + s B (A_r x_r))``."""
    x, wt, a, b = case
    k = K // tp
    parts = []
    for r in range(tp):
        ks = slice(r * k, (r + 1) * k)
        xr, wr, ar = x[:, ks].contiguous(), wt[:, ks].contiguous(), a[:, ks].contiguous()
        p = sm.strict_linear(xr, wr)
        if per_rank:
            p[ROWS] = sm.lora_add(p[ROWS], sm.lora_delta(xr[ROWS], ar, b), SCALE)
        else:
            p[ROWS] = sm.row_lora_partial(xr[ROWS], wr, ar, b, SCALE, tp)
        parts.append(p)
    return sm.fixed_tree(parts)


def test_row_per_rank_lora_does_not_depend_on_the_tp_size(env):
    """Trainer TP8, rollout attention TP4. Equal while ``B`` is zero, not after."""
    case = _row_case(3)
    want = _miles_unreduced_row(case, 8)
    # one slice per rank at the canonical TP: Miles' order, so TP8 runs keep their bits
    assert torch.equal(_bits(want), _bits(_miles_unreduced_row(case, 8, per_rank=True)))
    for tp in (1, 2, 4):
        assert torch.equal(_bits(_miles_unreduced_row(case, tp)), _bits(want))
        # sabotage: the per-rank order rounds elsewhere at any other TP size
        assert not torch.equal(_bits(_miles_unreduced_row(case, tp, per_rank=True)), _bits(want))
        zero_b = (*case[:3], torch.zeros_like(case[3]))
        assert torch.equal(
            _bits(_miles_unreduced_row(zero_b, tp, per_rank=True)),
            _bits(_miles_unreduced_row(zero_b, 8)),
        )


def test_row_per_rank_lora_rollout_tp2_equals_trainer_tp8(env):
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.full_seams import (
        ROW_PER_RANK,
    )

    case = _row_case(3)
    want = _miles_unreduced_row(case, 8)
    for got in _row_rollout(env, ROW_PER_RANK, case):
        assert torch.equal(_bits(got), _bits(want))


def test_row_lora_refuses_layouts_without_canonical_slices(env):
    x, wt, a, b = _row_case(4)
    with pytest.raises(ValueError, match="does not divide"):
        sm.row_lora_partial(x, wt, a, b, SCALE, 16)
    with pytest.raises(ValueError, match="leaf-aligned"):
        sm.row_lora_partial(x[:, :128], wt[:, :128], a[:, :128], b, SCALE, 1)


def _row_lora_grads(case, dy, tp: int):
    """Gradients of ``x``, ``A``, ``B`` for the KDA ``o_proj`` of a trainer at TP ``tp``. Megatron's
    all-reduce hands every rank the same ``dy``."""
    x, a, b = (t.clone().requires_grad_() for t in (case[0], case[2], case[3]))
    k = K // tp
    for r in range(tp):
        ks = slice(r * k, (r + 1) * k)
        part = sm.row_lora_partial(x[:, ks], case[1][:, ks], a[:, ks], b, SCALE, tp)
        part.backward(dy)
    return x.grad, a.grad, b.grad


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_row_lora_trains_at_every_tp_size(env, monkeypatch, tp):
    """On a GPU the slices of a rank are added by an extension kernel, and autograd does not see
    those. Below TP8 the adapter, and every layer below it, once lost their gradient that way."""
    case = x, w, a, b = _row_case(6)
    dy = _rand(torch.Generator().manual_seed(7), T, H)
    want = _row_lora_grads(case, dy, tp)  # on the CPU: autograd through the reference tree
    calls = []

    def kernel(parts, live=None):
        calls.append(len(parts))
        return sm.fixed_tree_reference([p.detach() for p in parts])

    from rl_engine.backends import extension

    monkeypatch.setattr(extension, "_C", types.SimpleNamespace(k31_fixed_tree=kernel))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    got = _row_lora_grads(case, dy, tp)
    assert calls == ([] if tp == 8 else [8 // tp] * tp)
    for name, p, q in zip("xAB", got, want):
        assert p is not None and torch.equal(_bits(p), _bits(q)), name
    x, w, a, b, dy = (t.double() for t in (x, w, a, b, dy))
    back = SCALE * dy @ b
    for name, p, q in zip("xAB", got, (dy @ w + back @ a, back.T @ x, SCALE * dy.T @ (x @ a.T))):
        assert (p.double() - q).norm() < 0.02 * q.norm(), name


@pytest.mark.parametrize("tp", [4, 8])
def test_trainer_hook_replaces_the_per_rank_order(env, monkeypatch, tp):
    """``_hook_miles_lora`` on a stand-in with Miles' attach order: wrap the host, then bind it."""
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full

    visits: list[str] = []
    monkeypatch.setattr(strict_full, "_active", lambda op: True)
    monkeypatch.setattr(strict_full, "_visit", lambda op, entry, **k: visits.append(entry))

    class LoRAUnreducedRowLinear:
        param_prefix = "o"

        def __init__(self, a, b):
            self.o_A, self.o_B = a, b
            lora = types.SimpleNamespace(scale=SCALE, dropout=0.0)
            self.context = types.SimpleNamespace(lora=lora, tp_size=tp)

        def bind_host(self, host):
            self.host = host

    class LoRALinear:
        def bind_host(self, host):
            pytest.fail("the KDA adapter has its own bind_host here")

    module = types.SimpleNamespace(
        LoRALinear=LoRALinear, LoRAUnreducedRowLinear=LoRAUnreducedRowLinear
    )
    strict_full._hook_miles_lora(module)
    strict_full._hook_miles_lora(module)  # idempotent

    x, wt, a, b = _row_case(5)
    k = K // tp
    xr, wr, ar = (t[:, :k].contiguous() for t in (x, wt, a))
    b = b.clone().requires_grad_(True)
    host = torch.nn.Linear(k, H, bias=False, dtype=torch.bfloat16)
    host.weight = torch.nn.Parameter(wr, requires_grad=False)
    native = host.forward
    host.forward = lambda x: native(x) + 1000  # Miles' composed forward: must not run
    LoRAUnreducedRowLinear(ar, b).bind_host(host)
    out = host(xr.view(T, 1, k))  # [s, b, K_r], as the trainer calls it
    want = sm.row_lora_partial(xr, wr, ar, b.detach(), SCALE, tp)
    assert torch.equal(_bits(out.view(T, H).detach()), _bits(want))
    assert visits == ["LoRAUnreducedRowLinear"]
    out.float().sum().backward()
    # d/dB sum(s B A x) = s * 1 (A x)^T, whatever the slicing
    grad = SCALE * (xr.float() @ ar.float().t()).sum(0).expand(H, R)
    assert torch.allclose(b.grad.float(), grad, rtol=0.1, atol=0.5)

    monkeypatch.setattr(strict_full, "_active", lambda op: False)
    assert host(xr).float().min() > 500  # native mode: Miles' forward untouched
