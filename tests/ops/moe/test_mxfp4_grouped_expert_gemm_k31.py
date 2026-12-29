# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi K3.1 grouped experts. CPU references and Hopper-only strict execution."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from rl_engine.backends.cuda.moe import k31_grouped_matmul as grouped
from rl_engine.backends.cuda.moe import latent_expert_mapping as dense
from rl_engine.backends.cuda.moe import mxfp4_grouped_expert_gemm as backend
from rl_engine.backends.cuda.moe.k31_grouped_matmul import GroupedRows, grouped_dot, quantized_input
from rl_engine.backends.extension import _C
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.mxfp4_grouped_gemm import (
    check_decode,
    check_keys,
    check_p,
    finite,
    ids_from_offsets,
    inverse_slots,
)
from rl_engine.moe.mx_format import mx_dequantize, mx_quantize
from rl_engine.ops.activation.situ_glu import situ_glu
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.moe.latent_expert_mapping import build_k31_expert_dispatch_map
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    W4A8,
    W4A16,
    K31ExpertLoRASpec,
    K31GroupedWeight,
    K31MXFP4ExpertCompute,
)
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import K31MXFP4GroupedGemmContract as Contract
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_ep_combine as combine
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_grouped_gemm as project
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    k31_mxfp4_grouped_gemm_provenance as provenance,
)
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_routed_expert_mlp as mlp
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    load_k31_grouped_weight,
    require_k31_grouped_compatibility,
    validate_k31_dispatcher_ranges,
)
from rl_engine.ops.moe.mxfp4_weight_dequant import validate_k31_mxfp4_weight_pair as validate
from rl_engine.reference.moe import mxfp4_grouped_expert_gemm as ref

BF = torch.bfloat16
HOPPER = pytest.mark.skipif(
    not (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    ),
    reason="requires Hopper SM90",
)
CPU = torch.device("cpu")
CFG = Contract(ep_size=32, shared_grad_scope="rank_local")


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
    ):
        torch.manual_seed(92422)
        yield


def bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    view = {BF: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def accurate(actual, expected, gradient=True, element=False):
    tol = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class="elementwise" if element else "reduction",
        dtype=actual.dtype,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    torch.testing.assert_close(actual.to(expected.dtype), expected, atol=tol.atol, rtol=tol.rtol)


def dense_dot(x, w):
    """Independent item 21 dense GEMM on one fully decoded expert in router order.

    Use a different tile shape and no group offsets. Keep the FP32 accumulator
    so adapter rounding and all downstream bits are checked independently.
    """
    import triton

    a, b = x.bfloat16().contiguous(), w.bfloat16().t()
    m, k = a.shape
    n = b.shape[1]
    out = x.new_empty((m, n), dtype=torch.float32)
    grid = (triton.cdiv(m, 64) * triton.cdiv(n, 128),)
    dense._gemm[grid](a, b, out, m, n, k, *a.stride(), *b.stride(), 64, 128, 64)
    return out


def activation(z, p, dh=None):
    with torch.enable_grad():
        z = z.detach().requires_grad_()
        p = p.detach().requires_grad_()
        h = situ_glu(z, beta=4.0, linear_beta=25.0, routing_weights=p)
        if dh is None:
            return h.detach()
        return torch.autograd.grad(h, (z, p), dh)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ep_rank": 1},
        {"ep_size": 3},
        {"layer_idx": 0},
        {"layer_idx": 93},
        {"profile": "fp8"},
        {"route_weight_placement": "both"},
        {"route_weight_placement": "combine"},
        {"profile": "k31-mxfp4-w4a16-grouped-v1"},
        {"shared_grad_scope": "allreduce"},
    ],
)
def test_invalid_contract(kwargs):
    with pytest.raises(ValueError):
        Contract(**kwargs)


def test_identity_and_placement():
    assert Contract(ep_size=32, ep_rank=31).owner.experts == tuple(range(868, 896))
    w = validate(torch.zeros(1, 16, dtype=torch.uint8), torch.zeros(1, 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match="owner order"):
        K31GroupedWeight(w, "w2", 1, tuple(reversed(range(28))))
    with pytest.raises(ValueError, match="shape"):
        K31GroupedWeight(w, "w2", 1, tuple(range(28)))
    with pytest.raises(ValueError, match="order"):
        load_k31_grouped_weight(
            [{"layers.1.block_sparse_moe.experts.1.w1": torch.empty(0)}] * 28, "w13", contract=CFG
        )
    for p, required in [(None, True), (torch.ones(1), False)]:
        with pytest.raises(ValueError, match="exactly"):
            check_p(p, (1,), CPU, required=required)
    with pytest.raises(ValueError, match="finite"):
        check_p(torch.tensor([float("nan")]), (1,), CPU, required=True)
    with pytest.raises(ValueError, match="SM90"):
        combine(torch.empty(0, 3584, dtype=BF), torch.empty(0, 16))


@pytest.mark.parametrize(
    "scale,mag,ok",
    [
        (0, 7, True),
        (253, 5, True),
        (253, 6, False),
        (254, 3, True),
        (254, 4, False),
        (255, 0, False),
    ],
)
def test_extreme_decode(scale, mag, ok):
    def check():
        data = torch.full((1, 16), mag << 4, dtype=torch.uint8)
        check_decode(validate(data, torch.tensor([[scale]], dtype=torch.uint8)))

    if ok:
        check()
    else:
        with pytest.raises(ValueError):
            check()


def test_adapters_and_scales():
    a = torch.empty(1, 3, 7, dtype=BF)
    b = torch.empty(1, 2, 3, dtype=BF)
    assert K31ExpertLoRASpec(a, b, 3.3).scale == torch.tensor(1.1).item()
    for bad in (float("nan"), float("inf"), True, 1e50):
        with pytest.raises(ValueError):
            K31ExpertLoRASpec(a, b, bad)
    for invalid in (a.float(), a[:, :0], a[:, :2], a[0]):
        with pytest.raises(ValueError):
            K31ExpertLoRASpec(invalid, b, 1.0)


def test_descriptors_and_slots():
    offsets = torch.tensor([0, 1, 1, 3], dtype=torch.int32)
    assert ids_from_offsets(offsets, 3, 3, CPU).tolist() == [0, 2, 2]
    assert ids_from_offsets(offsets * 0, 0, 3, CPU).numel() == 0
    for bad in ([0, 2, 1, 3], [-1, 1, 2, 3], [0, 1, 3, 4], [1, 1, 2, 3]):
        with pytest.raises(ValueError):
            ids_from_offsets(torch.tensor(bad, dtype=torch.int32), 3, 3, CPU)
    with pytest.raises(ValueError):
        ids_from_offsets(offsets, 2**31, 3, CPU)
    check_keys(torch.tensor([0, 2**63 - 1]), 2, CPU)
    for keys in ([0, 0], [-1, 0]):
        with pytest.raises(ValueError):
            check_keys(torch.tensor(keys), 2, CPU)
    for value in (0, -1, 16):
        inv = torch.arange(16)
        inv[-1] = value
        with pytest.raises(ValueError):
            inverse_slots(inv, 16, CPU)
    validate_k31_dispatcher_ranges([(0, 1), (8, 0), (1, 2)])
    for ranges in ([(4, 2), (0, 2)], [(0, 2), (1, 2)], [(2**59, 1)]):
        with pytest.raises(ValueError):
            validate_k31_dispatcher_ranges(ranges)


def test_logical_provenance():
    ids = torch.arange(16).repeat(2, 1)
    p = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    tokens = torch.tensor([2**59 - 1, 0])

    def record(c=CFG, order=slice(None)):
        return provenance(
            c, topk_ids=ids[order], topk_weights=p[order], global_token_ids=tokens[order]
        )

    initial = record()
    assert initial["arch"] is initial["actual_kernel"] is initial["fallback"] is None
    require_k31_grouped_compatibility(initial, record(order=[1, 0]))
    assert initial["route_weight_placement"] == "situ_glu"
    for changed in (
        record(replace(CFG, profile=W4A8)),
        {**initial, "route_weight_placement": "combine"},
        {**initial, "tile_mnk": [1, 1, 1]},
    ):
        with pytest.raises(ValueError):
            require_k31_grouped_compatibility(initial, changed)
    p[0, 0] = -0.0
    with pytest.raises(ValueError, match="routes"):
        require_k31_grouped_compatibility(initial, record())


def test_provenance_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = provenance(CFG)
    assert info["requested_kernel"] == backend.KERNEL_ID
    assert info["arch"] is info["actual_kernel"] is info["fallback"] is None


@pytest.mark.parametrize("capability,arch", [((8, 0), "sm80"), ((9, 0), "sm90")])
def test_provenance_without_extension(monkeypatch, capability, arch):
    monkeypatch.setattr(backend, "_C", None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    info = provenance(CFG)
    assert info["arch"] == arch
    assert info["actual_kernel"] is info["fallback"] is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=HOPPER)])
def test_weighted_situ_route_gradient_order(device):
    # Saturate both branches so that the unweighted product is exactly 100.
    # Groups 0 and 256 cancel within virtual thread 0 before adding thread 1.
    z = torch.full((1, 6144), 1024.0, device=device, dtype=BF)
    p = torch.ones(1, device=device)
    dh = z.new_zeros((1, 3072))
    dh[0, 0], dh[0, 8], dh[0, 2048] = 2**24, 1, -(2**24)
    dp = ref.situ(z, p, dh)["dp"]
    assert dp.item() == 100.0
    if device == "cuda":
        bits(activation(z, p, dh)[1], dp)


def test_fixed_orders():
    terms = torch.zeros(16, 3584, dtype=BF)
    terms[:4, 0] = torch.tensor([2**24, 1, -(2**24), 1])
    assert ref.slot_sum(terms)[0, 0] == 1
    bits(ref.slot_sum(terms.fill_(-0.0)), torch.full((1, 3584), -0.0, dtype=BF))
    x = torch.zeros(1, 512)
    x[0, [0, 8, 256]] = torch.tensor([2.0**24, 1.0, -(2.0**24)])
    assert ref.dot(x, torch.ones_like(x), down=True).item() == 1
    assert ref.dot(x, torch.ones_like(x)).item() == 0
    x.zero_()[0, 0] = 1.0625
    assert mx_dequantize(mx_quantize(x, "e4m3"))[0, 0] == 1


def _bank(name, raw, scale):
    return K31GroupedWeight(validate(raw, scale), name, 1, CFG.owner.experts)


@pytest.fixture(scope="module")
def banks():
    gen = torch.Generator(device="cuda").manual_seed(92422)

    def make(name, n, k):
        raw = torch.randint(
            0, 256, (28, n, k // 2), device="cuda", generator=gen, dtype=torch.uint8
        )
        scales = torch.randint(
            114, 119, (28, n, k // 32), device="cuda", generator=gen, dtype=torch.uint8
        )
        raw[1].zero_()
        scales[1].fill_(127)
        if name == "w13":
            raw[1, 0, 0] = 2
            raw[1, 3072, 0] = 32
        else:
            raw[1, 0, 0] = 5
        return _bank(name, raw, scales)

    return make("w13", 6144, 3584), make("w2", 3584, 3072)


def offset(ids):
    return torch.searchsorted(
        ids, torch.arange(29, device="cuda", dtype=torch.int32), out_int32=True
    )


def rand(*shape, grad=False):
    return (torch.randn(*shape, device="cuda", dtype=BF) * 0.125).requires_grad_(grad)


def adapter(proj="w2", shared=True):
    k, n = (3584, 6144) if proj == "w13" else (3072, 3584)
    size = 1 if shared else 28
    return K31ExpertLoRASpec(rand(size, 3, k, grad=True), rand(size, n, 3, grad=True), 3.3)


@pytest.mark.parametrize(
    "lengths",
    [
        [0] * 28,
        [0, 1, 0, 2, 0],
        [1] * 896,
        [0, 129, 256, 0, 127, 1, 0, 0, 65537],
        [i * 181 % 521 if i % 3 else 0 for i in range(112)],
    ],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=HOPPER)])
def test_tile_plan(lengths, device):
    offsets = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
    active = [i for i, n in enumerate(lengths) if n]
    limit = min(sum(lengths), len(lengths))
    capacity = grouped.tile_capacity(sum(lengths), len(lengths))
    expected = [
        [slot, begin, int(offsets[expert + 1])]
        for slot, expert in enumerate(active)
        for begin in range(int(offsets[expert]), int(offsets[expert + 1]), grouped.BLOCK_M)
    ]
    assert len(expected) <= capacity <= sum(lengths)
    if device == "cuda":
        plan = GroupedRows.from_offsets(offsets.cuda(), sum(lengths))
        assert plan.active.tolist() == active + [len(lengths)] * (limit - len(active))
        assert plan.tiles.T.tolist() == expected + [[-1] * 3] * (capacity - len(expected))


@HOPPER
def test_eager_finite_checks_stay_on_device(monkeypatch):
    x = rand(8, 3584)
    p = torch.rand(8, device="cuda")

    def reject_readback(*args, **kwargs):
        pytest.fail("unexpected eager scalar readback")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", reject_readback)
        patch.setattr(torch.Tensor, "__bool__", reject_readback)
        finite(x, "activation")
        check_p(p, (8,), p.device, required=True)
    torch.cuda.synchronize()


@HOPPER
def test_quantized_input_matches_block32_oracle():
    x = rand(7, 3584)
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2].fill_(2.0**-126)
    x[3].fill_(2.0**-133)
    x[4].fill_(2.0**120)
    expected = mx_dequantize(mx_quantize(x, "e4m3")).bfloat16()
    bits(quantized_input(x), expected)


@HOPPER
def test_selected_decoder_and_multiple_windows(banks, monkeypatch):
    bank = banks[1].weight
    raw, scales = bank._packed, bank._scales
    selected = torch.tensor([27, 2, 28], device="cuda", dtype=torch.int32)
    scratch = torch.full((3, 3584, 3072), 1.0, device="cuda", dtype=BF)
    _C.k31_mxfp4_dequant_selected(raw, scales, selected, scratch)
    for j, expert in enumerate((27, 2)):
        bits(scratch[j], _C.k31_mxfp4_dequant_bf16(raw[expert], scales[expert]))
    assert (scratch[2] == 1).all()
    aliased = raw[:4].view(BF).view_as(scratch[:1])
    with pytest.raises(RuntimeError, match="memory location"):
        _C.k31_mxfp4_dequant_selected(raw, scales, selected[:1], aliased)
    with pytest.raises(RuntimeError, match="scratch"):
        _C.k31_mxfp4_dequant_selected(raw, scales, selected, scratch[:1])
    with pytest.raises(RuntimeError, match="selection"):
        _C.k31_mxfp4_dequant_selected(raw, scales, selected[:0], scratch[:0])
    ids = torch.tensor([0, 3, 7, 12, 13] + [27] * 129, dtype=torch.int32, device="cuda")
    plan = GroupedRows.from_offsets(offset(ids), len(ids))
    x = rand(len(ids), 3072)
    g = rand(len(ids), 3584)
    y = grouped_dot(x, raw, scales, plan)
    dx = grouped_dot(g, raw, scales, plan, dx=True)
    monkeypatch.setattr(grouped, "WINDOW", 3)
    bits(y, grouped_dot(x, raw, scales, plan))
    bits(dx, grouped_dot(g, raw, scales, plan, dx=True))


@HOPPER
def test_unweighted_combine_and_inverse():
    storage = rand(32 * 3584 + 1)
    rows = storage[1:].view(32, 3584).requires_grad_()
    p = torch.rand(2, 16, device="cuda")
    g = rand(2, 3584)
    inv = torch.randperm(32, device="cuda").reshape(2, 16)
    y = combine(rows, inv=inv)
    (dy,) = torch.autograd.grad(y, rows, g)
    bits(y, ref.slot_sum(rows[inv]))
    bits(y, combine(rows, inv=torch._neg_view(-inv)))
    bits(dy[inv], g[:, None].expand(-1, 16, -1))
    with pytest.raises(ValueError, match="exactly"):
        combine(rows, p, inv=inv)
    with pytest.raises(ValueError, match="situ_glu"):
        combine(rows, p, inv=inv, route_weight_placement="combine")
    for bad in (inv * 0, inv + 1, inv[:1]):
        with pytest.raises(ValueError):
            combine(rows, inv=bad)
    empty = torch.empty(0, 16, 3584, dtype=BF, device="cuda", requires_grad=True)
    combine(empty).sum().backward()
    assert empty.grad.shape == empty.shape
    neg = torch.full_like(rows, -0.0)
    neg[:4, 0] = torch.tensor([2**24, 1, -(2**24), 1], device="cuda")
    result = combine(neg)
    bits(result, ref.slot_sum(neg))
    assert result[0, 0] == 1 and result[1, 0].view(torch.int16) == -32768


@HOPPER
def test_placement_rounding(banks):
    x = rand(16, 3584).zero_()
    x[0, 0], x[0, 1] = 0.03125, 0.21875
    p = torch.full((16,), 0.073, device="cuda", requires_grad=True)
    off = offset(torch.ones(16, device="cuda", dtype=torch.int32))
    rows = mlp(x, *banks, off, contract=CFG, p_s=p)
    out = combine(rows)
    (dp,) = torch.autograd.grad(out[0, 0], p)
    assert (out[0, 0].item(), dp[0].item()) == (0.000762939453125, 0.010413632728159428)
    # Negative control: moving the scale past the BF16 casts changes both bits.
    unweighted = mlp(x, *banks, off, contract=CFG, p_s=torch.ones_like(p))
    late = ref.slot_sum(unweighted, p[None])
    (late_dp,) = torch.autograd.grad(late[0, 0], p)
    assert (late[0, 0].item(), late_dp[0].item()) == (0.000759124755859375, 0.0103759765625)
    with pytest.raises(ValueError, match="exactly"):
        mlp(x, *banks, off, contract=CFG)


@HOPPER
def test_native_lora_down_order_and_unquantized_input(banks):
    x = torch.zeros(2, 3072, device="cuda", dtype=BF)
    x[0, 0], x[0, 8], x[0, 256], x[1, 0] = 2**24, 1, -(2**24), 1.0625
    ids = torch.ones(2, dtype=torch.int32, device="cuda")
    a = torch.ones(1, 1, 3072, device="cuda", dtype=BF)
    b = torch.ones(1, 3584, 1, device="cuda", dtype=BF)
    u = _C.k31_grouped_expert_lora_down(x, a, torch.zeros_like(ids))
    assert u.tolist() == [[1.0], [1.0625]]
    y = project(
        x,
        banks[1],
        offset(ids),
        contract=replace(CFG, profile=W4A8),
        lora=K31ExpertLoRASpec(a, b, 1.0),
    )
    # Expert 1's frozen down projection writes only the first feature.
    bits(y[:, 1:], u.bfloat16().expand(-1, 3583))


@HOPPER
@pytest.mark.parametrize("profile", [W4A16, W4A8])
def test_adapter_joint_cast_and_ste(banks, profile):
    bank = banks[1]
    ids = torch.zeros(3, dtype=torch.int32, device="cuda")
    keys = torch.tensor([16, 2**63 - 1, 1], device="cuda")
    spec = adapter()
    x = rand(3, 3072, grad=True)
    g = rand(3, 3584)
    y = project(
        x,
        bank,
        offset(ids),
        contract=replace(CFG, profile=profile),
        lora=spec,
        global_slot_keys=keys,
    )
    dx, da, db = torch.autograd.grad(y, (x, spec.a, spec.b), g)
    expected = ref.projection(x, bank, ids, lora=spec, profile=profile, base_dot=dense_dot)
    vjp = ref.projection_vjp(
        g, x, bank, ids, lora=spec, u=expected["u"], keys=keys, base_dot=dense_dot
    )
    bits(y, expected["y"].bfloat16())
    bits(dx, vjp["dx"].bfloat16())
    bits(da, vjp["da"].bfloat16())
    bits(db, vjp["db"].bfloat16())
    bits(_C.k31_mxfp4_lora_vjp(vjp["d"], spec.b, ids), vjp["du"])
    if profile == W4A8:
        q = mx_quantize(x, "e4m3")
        codes, scales, _ = _C.mxfp8_act_quant_forward(x, True)
        bits(q.codes, codes)
        bits(q.scales, scales)


@HOPPER
@pytest.mark.parametrize("profile", [W4A16, W4A8])
@pytest.mark.parametrize("adapters", ["none", "shared", "per_expert", "first", "last"])
def test_owner_invariance_and_gradients(banks, profile, adapters):
    c = replace(CFG, profile=profile)
    shared = adapters == "shared"
    a = None if adapters in ("none", "last") else adapter("w13", shared)
    b = None if adapters in ("none", "first") else adapter("w2", shared)
    params = [p for spec in (a, b) if spec is not None for p in (spec.a, spec.b)]
    ids = torch.tensor([0, 0, 0, 27], device="cuda", dtype=torch.int32)
    x = rand(len(ids), 3584, grad=True)
    p = torch.rand(len(ids), device="cuda", requires_grad=True)
    g = rand(len(ids), 3584)
    keys = torch.tensor([31, 3, 11, 2**63 - 1], device="cuda")

    def call(sel):
        xx = x[sel]
        ps = p[sel]
        y = mlp(
            xx,
            *banks,
            offset(ids[sel]),
            contract=c,
            p_s=ps,
            global_slot_keys=keys[sel],
            lora13=a,
            lora2=b,
        )
        pairs = torch.cat((y[:, None], y.new_zeros(len(y), 15, 3584)), 1)
        out = combine(pairs)
        grads = torch.autograd.grad(out, (xx, ps, *params), g[sel])
        return y, *grads

    base = call(slice(None))
    perm = torch.tensor([2, 1, 0, 3], device=x.device)
    shuffled = call(perm)
    single = call(slice(1, 2))
    for i, (actual, other) in enumerate(zip(base, shuffled, strict=True)):
        bits(actual, other[perm] if i < 3 else other)
        if i < 3:
            bits(actual[1:2], single[i])
        elif not shared:
            assert actual[1:-1].count_nonzero() == 0
    for bank in banks:
        assert bank.weight._packed.grad is None and bank.weight._scales.grad is None


@HOPPER
@pytest.mark.parametrize("shared", [True, False])
def test_canonical_session_splits_and_reused_keys(banks, shared):
    spec = adapter(shared=shared)
    x = rand(6, 3072)
    g = rand(6, 3584)
    keys = torch.tensor([25, 1, 14, 11, 12, 3], device="cuda")
    ids = torch.tensor([0, 0, 0, 0, 27, 27], device="cuda", dtype=torch.int32)

    def call(sel, q):
        view = replace(spec, a=spec.a.view_as(spec.a), b=spec.b.view_as(spec.b))
        return project(
            x[sel], banks[1], offset(ids[sel]), contract=CFG, lora=view, global_slot_keys=q
        )

    y = call(slice(None), keys)
    expected = torch.autograd.grad(y, (spec.a, spec.b), g, retain_graph=True)
    for a, b in zip(expected, torch.autograd.grad(y, (spec.a, spec.b), g), strict=True):
        bits(a, b)
    for reverse in (False, True):
        for chunks in ([slice(0, 0), slice(3), slice(3, 6)], [slice(i, i + 1) for i in range(6)]):
            spec.a.grad = spec.b.grad = None
            with canonical_backward_session() as session:
                buf = torch.empty_like(keys)
                results = []
                for sel in chunks:
                    q = buf[: len(keys[sel])].copy_(keys[sel])
                    results.append((call(sel, q), g[sel]))
                buf.zero_()
                with pytest.raises(ValueError, match="duplicate"):
                    call(slice(1), keys[:1])
                with pytest.raises(RuntimeError, match="incomplete"):
                    session.validate_complete()
                for out, dy in reversed(results) if reverse else results:
                    out.backward(dy)
                session.validate_complete()
            bits(spec.a.grad, expected[0])
            bits(spec.b.grad, expected[1])
    with canonical_backward_session() as session:
        empty = call(slice(0), keys[:0])
        grads = torch.autograd.grad(empty, (spec.a, spec.b), g[:0])
        assert all(t.count_nonzero() == 0 for t in grads) and not session.uses
        session.validate_complete()


@HOPPER
@pytest.mark.parametrize("shared", [True, False])
def test_capture_active_rows_and_session(banks, shared):
    spec = adapter(shared=shared)
    x = rand(4, 3072)
    g = rand(4, 3584)
    active = torch.zeros(4, device="cuda", dtype=torch.bool)
    keys = torch.arange(4, device="cuda")
    ids = torch.zeros(4, device="cuda", dtype=torch.int32)

    def compute():
        with canonical_backward_session() as session:
            out = []
            for sel in (slice(0, 2), slice(2, 4)):
                out.append(
                    project(
                        x[sel],
                        banks[1],
                        offset(ids[sel]),
                        contract=CFG,
                        lora=spec,
                        global_slot_keys=keys[sel],
                        active_mask=active[sel],
                    )
                )
            y = torch.cat(out)
            da, db = torch.autograd.grad(y, (spec.a, spec.b), g)
            session.validate_complete()
            return y, da, db

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            saved = compute()
        for num in (0, 1, 4, 3, 0):
            active.copy_(torch.arange(4, device="cuda") < num)
            ids[-2:] = num
            keys.copy_(torch.arange(4, device="cuda").roll(num))
            graph.replay()
            for actual, want in zip(saved, compute(), strict=True):
                bits(actual, want)
    torch.cuda.current_stream().wait_stream(stream)


@HOPPER
def test_explicit_frozen_payload(banks):
    contract = replace(CFG, route_weight_placement="situ_glu")
    impl = K31MXFP4ExpertCompute(*banks, contract=contract)
    assert impl.experts == tuple(range(28))
    assert isinstance(impl.kernel_id, str)
    with pytest.raises(ValueError, match="autograd MLP"):
        K31MXFP4ExpertCompute(*banks, contract=contract, lora2=adapter())
    for m in (0, 3):
        ids = torch.arange(m, dtype=torch.int32, device="cuda")
        x = rand(m, 3584, grad=True)
        p = torch.rand(m, device="cuda", requires_grad=True)
        g = rand(m, 3584)
        y = mlp(x, *banks, offset(ids), contract=contract, p_s=p)
        dx, dp = torch.autograd.grad(y, (x, p), g)
        with torch.no_grad():
            out, ctx = impl.forward(x, ids, p)
            a, b = impl.backward(ctx, g)
            bits(out, y)
            bits(a, dx)
            bits(b, dp)
            with canonical_backward_session() as session:
                with pytest.raises(ValueError, match="global_slot_keys"):
                    impl.forward(x, ids, p)
                impl.forward(x, ids, p, global_slot_keys=ids.long())
                session.validate_complete()
    with pytest.raises(ValueError, match="grouped"):
        impl.forward(x, ids.flip(0), p)
    with pytest.raises(ValueError, match="global shared"):
        project(
            x,
            banks[0],
            offset(ids),
            contract=replace(CFG, shared_grad_scope="global"),
            lora=adapter("w13"),
        )


@HOPPER
def test_dynamic_rejections_and_native_checks(banks):
    x = rand(2, 3584)
    ids = torch.zeros(2, device="cuda", dtype=torch.int32)
    off = offset(ids)
    c = banks[0].weight
    p = torch.ones(2, device="cuda")
    scratch = x.new_empty((1, 6144, 3584))
    with pytest.raises(RuntimeError, match="selection"):
        _C.k31_mxfp4_dequant_selected(c._packed, c._scales, ids.long(), scratch)
    with pytest.raises(RuntimeError, match="scratch"):
        _C.k31_mxfp4_dequant_selected(c._packed, c._scales, ids, scratch)
    with pytest.raises(ValueError, match="duplicate"):
        mlp(x, *banks, off, contract=CFG, p_s=p, global_slot_keys=ids.long())
    with pytest.raises(ValueError, match="ownership"):
        mlp(x, *banks, off, contract=replace(CFG, ep_rank=1), p_s=p)
    with pytest.raises(ValueError, match="offsets"):
        project(x, banks[0], off + 1, contract=CFG)


@HOPPER
@pytest.mark.parametrize("profile", [W4A16, W4A8])
@pytest.mark.parametrize(
    "scope,layers",
    [
        ("none", ()),
        ("shared", (1,)),
        ("shared", (2,)),
        ("shared", (1, 2)),
        ("per_expert", (1,)),
        ("per_expert", (2,)),
        ("per_expert", (1, 2)),
    ],
    ids=["base", "shared13", "shared2", "shared", "local13", "local2", "local"],
)
def test_staged_chain_and_wide_audit(banks, profile, scope, layers, record_property):
    c = replace(CFG, profile=profile)
    shared = scope == "shared"
    ids = torch.tensor([0, 0, 27 if scope == "per_expert" else 0], dtype=torch.int32, device="cuda")
    keys = torch.tensor([16, 2**63 - 1, 1], device="cuda")
    a = adapter("w13", shared) if 1 in layers else None
    b = adapter("w2", shared) if 2 in layers else None
    x = rand(3, 3584, grad=True)
    g = rand(3, 3584)
    p = torch.rand(3, device="cuda", requires_grad=True)
    y = mlp(x, *banks, offset(ids), contract=c, p_s=p, global_slot_keys=keys, lora13=a, lora2=b)
    leaves = {"dx": x}
    for suffix, spec in (("13", a), ("2", b)):
        if spec is not None:
            leaves["da" + suffix] = spec.a
            leaves["db" + suffix] = spec.b
    if p is not None:
        leaves["dp"] = p
    actual = dict(zip(leaves, torch.autograd.grad(y, tuple(leaves.values()), g), strict=True))
    actual["y"] = y
    with torch.no_grad():
        z = project(x, banks[0], offset(ids), contract=c, lora=a)
        h = activation(z, p)
        if profile == W4A8:
            for v in (x, h):
                q = mx_quantize(v, "e4m3")
                codes, scales, _ = _C.mxfp8_act_quant_forward(v, True)
                bits(q.codes, codes)
                bits(q.scales, scales)
    h.requires_grad_()
    isolated = project(h, banks[1], offset(ids), contract=c, lora=b)
    bits(y, isolated)
    (dh,) = torch.autograd.grad(isolated, h, g)
    dz, owner_dp = activation(z, p, dh)
    bits(owner_dp, actual["dp"])
    actual.update(dh=dh, dz1=dz)
    expected = ref.mlp(
        x,
        *banks,
        ids,
        g,
        profile=profile,
        p_s=p,
        keys=keys,
        lora13=a,
        lora2=b,
        base_dot=dense_dot,
    )
    bits(z, expected["z1"])
    bits(h, expected["h"])
    for name, v in actual.items():
        bits(v, expected[name])
    for precision in (torch.float32, torch.float64):
        first = ref.projection(x, banks[0], ids, profile=profile, lora=a, dtype=precision)
        second = ref.projection(h, banks[1], ids, profile=profile, lora=b, dtype=precision)
        accurate(z, first["y"], gradient=False)
        accurate(h, ref.situ(z, p, dtype=precision)["h"], gradient=False, element=True)
        accurate(y, second["y"], gradient=False)
        # Hold the actual rounded stage inputs fixed for both precision audits.
        down = ref.projection_vjp(
            g, h, banks[1], ids, lora=b, u=second.get("u"), keys=keys, dtype=precision
        )
        act = ref.situ(z, p, dh, dtype=precision)
        up = ref.projection_vjp(
            dz, x, banks[0], ids, lora=a, u=first.get("u"), keys=keys, dtype=precision
        )
        accurate(dh, down["dx"])
        accurate(dz, act["dz1"], element=True)
        accurate(actual["dx"], up["dx"])
        accurate(owner_dp, act["dp"])
        for name, part in (("13", up), ("2", down)):
            for side in ("da", "db"):
                if side in part:
                    accurate(actual[side + name], part[side])
        # The wide chain uses the same input bytes but omits intermediate casts.
        wide = ref.mlp(
            x,
            *banks,
            ids,
            g,
            profile=profile,
            p_s=p,
            keys=keys,
            lora13=a,
            lora2=b,
            dtype=precision,
            staged=False,
        )
        assert all(torch.isfinite(v).all() for v in wide.values())
        for name, value in {"z1": z, "h": h, **actual}.items():
            delta = (value.to(precision) - wide[name]).abs()
            record_property(f"wide/{precision}/{name}/max_abs", float(delta.detach().max()))
            record_property(f"wide/{precision}/{name}/elements", delta.numel())


@HOPPER
@pytest.mark.parametrize("profile", [W4A16, W4A8])
def test_dispatch_through_home_vjp(banks, profile):
    # Route all slots to rank zero. The oracle stays in original token/slot
    # order throughout, independent of the dispatcher and its inverse.
    c = replace(CFG, profile=profile)
    ids = torch.stack([torch.randperm(16, device="cuda") for _ in range(2)]).int() + 3
    tokens = torch.tensor([2**59 - 1, 4], device="cuda")
    p = torch.rand(2, 16, device="cuda").softmax(1).requires_grad_()
    x, g = rand(2, 3584), rand(2, 3584)
    a, b = adapter("w13"), adapter("w2")
    plan = build_k31_expert_dispatch_map(ids, p, ep_size=32, global_token_ids=tokens)
    inv = plan.output_slot.argsort()
    rows = plan.gather_latent(x).detach().requires_grad_()
    y = mlp(
        rows,
        *banks,
        plan.expert_offsets,
        contract=c,
        global_slot_keys=plan.global_slot_keys,
        p_s=plan.route_weights,
        lora13=a,
        lora2=b,
    )
    comb = combine(y, inv=inv)
    dy, dx, dp, *grads = torch.autograd.grad(comb, (y, rows, p, a.a, a.b, b.a, b.b), g)
    d_lat = combine(dx, inv=inv, route_weight_placement="situ_glu")
    keys = (tokens[:, None] * 16 + torch.arange(16, device="cuda")).flatten()
    v = g.repeat_interleave(16, dim=0)
    upstream = v
    expected = ref.mlp(
        x.repeat_interleave(16, dim=0),
        *banks,
        ids.flatten(),
        upstream,
        profile=profile,
        p_s=p.flatten(),
        base_dot=dense_dot,
        keys=keys,
        lora13=a,
        lora2=b,
    )
    bits(dy[inv], upstream)
    bits(y[inv], expected["y"])
    bits(dx[inv], expected["dx"])
    bits(comb, ref.slot_sum(expected["y"]))
    bits(d_lat, ref.slot_sum(expected["dx"]))
    bits(dp.flatten(), expected["dp"])
    for val, name in zip(grads, ("da13", "db13", "da2", "db2"), strict=True):
        bits(val, expected[name])
    for dtype in (torch.float32, torch.float64):
        home = ref.slot_sum(y[inv], dtype=dtype, rounded=False)
        accurate(comb, home, gradient=False)
        accurate(d_lat, ref.slot_sum(dx[inv], dtype=dtype, rounded=False))
        accurate(dy[inv], v.to(dtype), element=True)


@HOPPER
def test_large_home_and_replay():
    rows = rand(4096, 16, 3584, grad=True)
    grad = rand(4096, 3584)

    def run(r, g):
        y = combine(r)
        (dy,) = torch.autograd.grad(y, r, g)
        return y, dy

    y, dy = run(rows, grad)
    for start in range(0, len(rows), 256):
        sel = slice(start, start + 256)
        bits(y[sel], ref.slot_sum(rows[sel]))
        bits(dy[sel], grad[sel, None].expand(-1, 16, -1))
    for t in (1, 8):
        result = run(rows[:t], grad[:t])
        for actual, want in zip(result, (y, dy), strict=True):
            bits(actual, want[:t])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        static = rows[:8].detach().clone().requires_grad_()
        run(static, grad[:8])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = run(static, grad[:8])
        for size in (1, 3, 8):
            with torch.no_grad():
                static.copy_(rows[size : size + 8])
            graph.replay()
            for actual, want in zip(replay, run(static, grad[:8]), strict=True):
                bits(actual, want)
    torch.cuda.current_stream().wait_stream(stream)


@HOPPER
@pytest.mark.parametrize(
    "key,value",
    [
        ("k31_mxfp4_grouped_gemm_kernel_id", "k31-mxfp4-tile8x128-sm90-v1"),
        ("k31_mxfp4_dequant_selected", None),
    ],
)
def test_kernel_identity_matches_loaded_extension(monkeypatch, key, value):
    loaded = provenance(CFG)
    assert loaded["arch"] == "sm90" and loaded["fallback"] is False
    assert loaded["actual_kernel"] == _C.k31_mxfp4_grouped_gemm_kernel_id
    monkeypatch.setattr(_C, key, value)
    unavailable = provenance(CFG)
    assert unavailable["arch"] == "sm90"
    assert unavailable["actual_kernel"] is unavailable["fallback"] is None
    with pytest.raises(ValueError, match="actual_kernel"):
        require_k31_grouped_compatibility(loaded, unavailable)
    with pytest.raises(RuntimeError, match="rebuild"):
        combine(rand(16, 3584))


@HOPPER
def test_provenance_uses_bank_device_with_host_routes(banks):
    ids = torch.arange(16).view(1, 16)
    info = provenance(
        CFG, weights=banks, topk_ids=ids, topk_weights=torch.ones_like(ids, dtype=torch.float32)
    )
    assert info["actual_kernel"] == _C.k31_mxfp4_grouped_gemm_kernel_id
    assert info["arch"] == "sm90" and info["fallback"] is False
    host = K31ExpertLoRASpec(
        torch.zeros(1, 1, 3584, dtype=BF), torch.zeros(1, 6144, 1, dtype=BF), 1.0
    )
    assert provenance(CFG, lora13=host)["actual_kernel"] is None
    with pytest.raises(ValueError, match="share a device"):
        provenance(CFG, weights=banks, lora13=host)


@HOPPER
def test_provenance_requires_triton_and_sm90(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    info = provenance(CFG)
    assert info["arch"] == "sm89"
    assert info["actual_kernel"] is info["fallback"] is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(grouped, "triton", None)
    info = provenance(CFG)
    assert info["arch"] == "sm90"
    assert info["actual_kernel"] is info["fallback"] is None


@HOPPER
@pytest.mark.parametrize("n,k", [(6144, 3584), (3584, 3072)])
def test_packed_dot_all_finite_scale_and_nibble_pairs(n, k):
    # Isolate each nibble in the last K block with one-hot row inputs.
    # Each E8M0 scale sees every E2M1 code that yields a finite weight.
    row = torch.arange(n, device="cuda")
    col = torch.arange(32, device="cuda")
    scale = row % 255
    code = (row[:, None] // 255 + col) % 16
    overflow = ((scale[:, None] == 253) & ((code & 7) >= 6)) | (
        (scale[:, None] == 254) & ((code & 7) >= 4)
    )
    code = code.masked_fill(overflow, 0)
    raw = torch.zeros(1, n, k // 2, device="cuda", dtype=torch.uint8)
    raw[0, :, -16:] = code[:, ::2] | (code[:, 1::2] << 4)
    scales = torch.full((1, n, k // 32), 127, device="cuda", dtype=torch.uint8)
    scales[0, :, -1] = scale
    lut = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    powers = torch.tensor([2.0**i for i in range(-127, 128)], device="cuda")
    values = torch.where(code < 8, lut[code & 7], -lut[code & 7]) * powers[scale, None]
    expected = torch.zeros_like(values) + values
    plan = GroupedRows.from_offsets(torch.tensor([0, 32], device="cuda", dtype=torch.int32), 32)
    x = torch.zeros(32, k, device="cuda", dtype=BF)
    x[col, k - 32 + col] = 1
    for mx in (False, True):
        bits(grouped_dot(quantized_input(x) if mx else x, raw, scales, plan, fp32=True), expected.T)
    g = torch.zeros(32, n, device="cuda", dtype=BF)
    selected = (col + 1) * 127 % n
    g[col, selected] = 1
    dx = torch.zeros_like(x, dtype=torch.float32)
    dx[:, -32:] = expected[selected]
    bits(grouped_dot(g, raw, scales, plan, dx=True, fp32=True), dx)


@HOPPER
@pytest.mark.parametrize("profile", [W4A16, W4A8])
@pytest.mark.parametrize("projection", [0, 1])
def test_expert_runs_match_single_row_dots(banks, profile, projection):
    w = banks[projection].weight
    _, n, k = w.shape
    # Empty groups, a full tile plus tail, and a run in the last expert.
    lengths = [16, 9, 7, 1, 2, 4, 1, 8, 15, 129, 3]
    experts = [0, 2, 3, 5, 6, 8, 13, 14, 15, 16, 27]
    ids = torch.tensor(
        [e for e, size in zip(experts, lengths, strict=True) for _ in range(size)],
        dtype=torch.int32,
        device="cuda",
    )
    x = rand(len(ids) * k + 1)[1:].reshape(-1, k)
    g = rand(len(ids) * n + 1)[1:].reshape(-1, n)

    def run(sel):
        plan = GroupedRows.from_offsets(offset(ids[sel]), len(ids[sel]))
        v = quantized_input(x[sel]) if profile == W4A8 else x[sel]
        return (
            grouped_dot(v, w._packed, w._scales, plan, fp32=True),
            grouped_dot(g[sel], w._packed, w._scales, plan, dx=True, fp32=True),
        )

    together = run(slice(None))
    for start in range(len(x)):
        sel = slice(start, start + 1)
        for packed, scalar in zip(together, run(sel), strict=True):
            bits(packed[sel], scalar)
    misaligned = torch.empty(w._packed[0].numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    misaligned = misaligned.view_as(w._packed[:1]).copy_(w._packed[:1])
    plan = GroupedRows.from_offsets(offset(ids[:16])[:2], 16)
    v = quantized_input(x[:16]) if profile == W4A8 else x[:16]
    check = grouped_dot(v, misaligned, w._scales[:1], plan, fp32=True)
    bits(together[0][:16], check)


@HOPPER
def test_graph_owner_occupancies_and_situ(banks):
    x = rand(17, 3584, grad=True)
    p = torch.rand(17, device="cuda", requires_grad=True)
    ids = torch.zeros(17, device="cuda", dtype=torch.int32)
    g = rand(17, 3584)

    def run():
        y = mlp(
            x,
            *banks,
            offset(ids),
            contract=replace(CFG, route_weight_placement="situ_glu", profile=W4A8),
            p_s=p,
        )
        return y, *torch.autograd.grad(y, (x, p), g)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for split in (0, 1, 8, 15, 17):
            ids.fill_(27)
            ids[:split] = 0
            with torch.no_grad():
                p.uniform_()
            graph.replay()
            for got, expected in zip(captured, run(), strict=True):
                bits(got, expected)
    torch.cuda.current_stream().wait_stream(stream)


def _graph_fault(name):
    # Each device assertion terminates just this process's CUDA context.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.arange(16, device="cuda")
        inv = q.clone()
        p = torch.ones(1, 16, device="cuda")
        z = torch.zeros(16, 3584, device="cuda", dtype=BF)
        off = torch.tensor([0, 16], device="cuda", dtype=torch.int32)

        def call():
            ids_from_offsets(off, 16, 1, z.device)
            check_keys(q, 16, z.device)
            check_p(p, (1, 16), z.device, required=True)
            return combine(z, inv=inv)

        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = call()
        graph.replay()
        stream.synchronize()
        if name == "keys":
            q[0] = 1
        elif name == "offsets":
            off[-1] = -1
        elif name == "activation":
            z[0, 0] = float("nan")
        elif name == "route":
            p[0, 0] = float("inf")
        else:
            inv[0] = 16
        graph.replay()
        stream.synchronize()
        print(output.shape)


@HOPPER
@pytest.mark.parametrize("fault", ["keys", "offsets", "route", "activation", "inverse"])
def test_invalid_graph_replay_in_isolated_process(fault):
    code = "import runpy,sys; runpy.run_path(sys.argv[1])['_graph_fault'](sys.argv[2])"
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(Path(__file__).resolve()), fault],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0 and "device-side assert" in result.stderr, result.stderr[-1200:]
