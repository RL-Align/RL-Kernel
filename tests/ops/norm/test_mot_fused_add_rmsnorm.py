# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BAGEL MoT norm precision, partition, VJP and packing invariance tests."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.mot_fused_add_rmsnorm import EPS, HIDDEN, validate_inputs
from rl_engine.ops.norm import MotRMSNormRoutes, mot_fused_add_rmsnorm
from rl_engine.reference.norm.mot_fused_add_rmsnorm import (
    MotFusedAddRMSNormReferenceOp,
    NativeMotFusedAddRMSNormOp,
)

_GOLD = MotFusedAddRMSNormReferenceOp()
_NATIVE = NativeMotFusedAddRMSNormOp()
_CONTRACT = load_contract()


def _close(actual, expected, judgment):
    spec = resolve_tolerance(
        _CONTRACT, judgment=judgment, op_class="reduction", dtype=torch.bfloat16
    )
    torch.testing.assert_close(actual.double(), expected.double(), atol=spec.atol, rtol=spec.rtol)


def _bits(left, right):
    assert left.dtype == right.dtype == torch.bfloat16
    assert torch.equal(left.contiguous().view(torch.int16), right.contiguous().view(torch.int16))


def _rand(*shape, seed=0, device="cpu"):
    values = torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
    return values.to(device=device, dtype=torch.bfloat16)


def _pack(nu, ng, device="cpu", add=True):
    n = nu + ng
    ids = torch.randperm(n, generator=torch.Generator().manual_seed(42)).to(device)
    return (
        _rand(n, HIDDEN, device=device),
        _rand(n, HIDDEN, seed=1, device=device) if add else None,
        _rand(HIDDEN, seed=2, device=device),
        _rand(HIDDEN, seed=3, device=device),
        ids[:nu].int(),
        ids[nu:],
    )


def _evaluate(op, args, dy, du, *, gold=False, freeze=False, routes=None):
    inputs = []
    for i, a in enumerate(args[:4]):
        if a is None:
            inputs.append(None)
            continue
        val = a.detach().double() if gold else a.detach()
        inputs.append(val.requires_grad_(i != 2 or not freeze))
    leaves = [v for v in inputs if v is not None and v.requires_grad]
    y, u = op(*inputs, *args[4:], routes=routes)
    outputs, grads = [], []
    for out, grad in ((y, dy), (u, du)):
        if grad is not None:
            outputs.append(out)
            grads.append(grad.to(out.dtype))
    vjp = torch.autograd.grad(outputs, leaves, grads, allow_unused=True)
    return (y.detach(), u.detach()) + tuple(
        torch.zeros_like(v) if g is None else g for v, g in zip(leaves, vjp, strict=True)
    )


@pytest.mark.parametrize("nu,ng", [(0, 0), (0, 7), (5, 0), (3, 33)])
@pytest.mark.parametrize("add", [False, True])
def test_oracle_matches_explicit_vjp_and_native(nu, ng, add):
    args = _pack(nu, ng, add=add)
    x, r, wu, wg, und, gen = args
    dy, du = _rand(*x.shape, seed=4), _rand(*x.shape, seed=5)
    y, u, *grads = _evaluate(_GOLD, args, dy, du, gold=True)
    assert all(g.dtype == torch.float64 for g in (y, u, *grads))
    native_y, native_u = _NATIVE(*args)
    _bits(native_u, u.bfloat16())
    _close(native_y, y, "forward_accuracy")
    assert torch.equal(u, (x + r if add else x).double())
    g = dy.double()
    g[und.long()] *= wu.double()
    g[gen] *= wg.double()
    inv = torch.rsqrt(u.square().mean(-1, keepdim=True) + EPS)
    v = u * inv
    dx = du.double() + inv * (g - v * (g * v).mean(-1, keepdim=True))
    dw = dy.double() * v.bfloat16().double()
    expected = [dx] * (2 if add else 1) + [dw[und.long()].sum(0), dw[gen].sum(0)]
    for got, want in zip(grads, expected, strict=True):
        torch.testing.assert_close(got, want, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("nu,ng,add", [(3, 33, True), (0, 7, False), (5, 0, False), (0, 0, True)])
def test_oracle_route_snapshot_matches_indices_and_gradients(nu, ng, add):
    args = _pack(nu, ng, add=add)
    x, _, _, _, und, gen = args
    routes = MotRMSNormRoutes(und, gen)
    dy, du = _rand(*x.shape, seed=4), _rand(*x.shape, seed=5)
    expected = _evaluate(_GOLD, args, dy, du, gold=True)

    # The packer may reuse its index buffers after the snapshot is built.
    und.zero_()
    gen.zero_()
    actual = _evaluate(_GOLD, args[:4], dy, du, gold=True, routes=routes)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rounding_boundaries_and_expert_isolation():
    args = _pack(2, 3)
    x, r, wu, wg, und, gen = args
    y, u = _GOLD(*args)
    unrounded = x.double() + r.double()
    assert not torch.equal(u, unrounded)
    v = u / torch.sqrt(u.square().mean(-1, keepdim=True) + EPS)
    # This witness distinguishes the pre-scale cast from a fused final cast.
    assert not torch.equal(y[gen].bfloat16(), (v[gen] * wg.double()).bfloat16())
    changed, _ = _GOLD(x, r, wu, -wg, und, gen)
    assert torch.equal(changed[und.long()], y[und.long()])
    assert torch.equal(changed[gen], -y[gen])


@pytest.mark.parametrize("und,gen", [([0, 0], [2]), ([0, 1], [1]), ([-1], [1, 2]), ([3], [1, 2])])
def test_reject_invalid_partition(und, gen):
    with pytest.raises(ValueError, match="partition"):
        MotRMSNormRoutes(torch.tensor(und), torch.tensor(gen))


def test_validate_and_snapshot():
    args = _pack(2, 3)
    x, r, wu, wg, und, gen = args
    routes = MotRMSNormRoutes(und, gen)
    before = _NATIVE(*args)
    und.fill_(0)
    gen.fill_(0)
    after = _NATIVE(x, r, wu, wg, routes=routes)
    _bits(before[0], after[0])
    with pytest.raises(ValueError, match="either"):
        _NATIVE(*args, routes=routes)
    with pytest.raises(ValueError, match="either"):
        _GOLD(*args, routes=routes)
    with pytest.raises(ValueError, match="cover"):
        _NATIVE(x[:3], r[:3], wu, wg, routes=routes)
    with pytest.raises(TypeError, match="int32"):
        MotRMSNormRoutes(und.float(), gen)
    with pytest.raises(ValueError, match="1-D"):
        MotRMSNormRoutes(und[:, None], gen)
    with pytest.raises(RuntimeError, match="CUDA or ROCm"):
        mot_fused_add_rmsnorm(x, r, wu, wg, routes=routes)


@pytest.mark.parametrize(
    "idx,change,exc",
    [
        (0, lambda x: x[:, :-1], ValueError),
        (0, lambda x: x.float(), TypeError),
        (1, lambda x: x[:1], ValueError),
        (2, lambda x: x[None, :], ValueError),
        (3, lambda x: x.half(), TypeError),
        (6, lambda x: 1e-5, ValueError),
    ],
)
def test_reject_wrong_profile(idx, change, exc):
    args = [*_pack(2, 3), EPS]
    args[idx] = change(args[idx])
    with pytest.raises(exc):
        validate_inputs(*args)


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")
    if torch.version.hip is not None:
        if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx942":
            pytest.skip("requires gfx942")
    elif torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+")
    return torch.device("cuda")


@pytest.mark.parametrize("nu,ng", [(0, 0), (7, 0), (0, 33), (2, 256), (67, 35)])
@pytest.mark.parametrize("add,freeze", [(True, False), (False, True)])
def test_gpu_vs_fp64(gpu, nu, ng, add, freeze):
    args = _pack(nu, ng, gpu, add)
    dy, du = [_rand(*args[0].shape, seed=i, device=gpu) for i in (4, 5)]
    actual = _evaluate(mot_fused_add_rmsnorm, args, dy, du, freeze=freeze)
    expected = _evaluate(_GOLD, args, dy, du, gold=True, freeze=freeze)
    _bits(actual[1], expected[1].bfloat16())
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.dtype == torch.bfloat16
        _close(got, want, "forward_accuracy" if i < 2 else "gradient_accuracy")


@pytest.mark.parametrize("use_y", [True, False])
def test_gpu_single_output_strides_and_cancellation(gpu, use_y):
    x, r, wu, wg, und, gen = _pack(3, 6, gpu)
    x = x.T.contiguous().T
    r[0] = -x[0]
    args = (x, r, wu, wg, und, gen)
    grad = _rand(1, HIDDEN, seed=71, device=gpu).expand_as(x)
    dy, du = (grad, None) if use_y else (None, grad)
    actual = _evaluate(mot_fused_add_rmsnorm, args, dy, du)
    expected = _evaluate(_GOLD, args, dy, du, gold=True)
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        _close(got, want, "forward_accuracy" if i < 2 else "gradient_accuracy")
    if not use_y:
        _bits(actual[2], grad)
        _bits(actual[3], grad)
        assert all(torch.count_nonzero(g) == 0 for g in actual[4:])


@pytest.mark.parametrize("fixed_gen", [False, True])
def test_gpu_modalities_and_pack_position_bitwise(gpu, fixed_gen):
    # Preserve the logical order within each expert while the physical order changes.
    k = 65
    fixed = [_rand(k, HIDDEN, seed=i, device=gpu) for i in range(4)]
    wu, wg = [_rand(HIDDEN, seed=i, device=gpu) for i in (9, 10)]
    baseline = None
    for other in (0, 2, 31, 32, 33, 129):
        ids = torch.randperm(k + other, generator=torch.Generator().manual_seed(other)).to(gpu)
        keep, rest = ids[:k], ids[k:]
        und, gen = (rest, keep) if fixed_gen else (keep, rest)
        values = [_rand(k + other, HIDDEN, seed=i + 11, device=gpu) for i in range(4)]
        for value, source in zip(values, fixed, strict=True):
            value[keep] = source
        x, r, dy, du = values
        args = (x, r, wu, wg, und, gen)
        y, u, dx, dr, dwu, dwg = _evaluate(mot_fused_add_rmsnorm, args, dy, du)
        check = (y[keep], u[keep], dx[keep], dr[keep], dwg if fixed_gen else dwu)
        if baseline is None:
            baseline = check
        for got, want in zip(check, baseline, strict=True):
            _bits(got, want)
        routes = MotRMSNormRoutes(und, gen)
        y2, u2 = mot_fused_add_rmsnorm(x, r, wu, wg, routes=routes)
        _bits(y, y2)
        _bits(u, u2)


def test_gpu_qwen_cast_and_weight_only_vjp(gpu):
    # Exactly 3/4 of the row is one. Rounding before scaling gives 1.59375
    # instead of the single-cast result 1.5859375 for the gen scale.
    x = torch.zeros((2, HIDDEN), device=gpu, dtype=torch.bfloat16)
    width = HIDDEN * 3 // 4
    x[:, :width] = 1
    wu = x.new_full((HIDDEN,), 1.75)
    wg = x.new_full((HIDDEN,), 1.375, requires_grad=True)
    und, gen = torch.tensor([1], device=gpu), torch.tensor([0], device=gpu)
    y, u = mot_fused_add_rmsnorm(x, None, wu, wg, und, gen)
    assert u.data_ptr() != x.data_ptr()
    _bits(u, x)
    _bits(y[0], x[0] * 1.59375)
    _bits(y[1], x[1] * 2.03125)
    (dw,) = torch.autograd.grad(y, wg, torch.ones_like(y))
    _bits(dw, x[0] * 1.15625)


def test_gpu_chunked_recompute_and_frozen_markers(gpu):
    x, r, wu, wg, und, gen = _pack(9, 68, gpu)
    dy, du = [_rand(*x.shape, seed=i, device=gpu) for i in (4, 5)]
    full = _evaluate(mot_fused_add_rmsnorm, (x, r, wu, wg, und, gen), dy, du, freeze=True)
    assert torch.count_nonzero(full[2][und.long()]) > 0
    for lo, hi in ((0, 1), (1, 34), (34, 77)):
        sl = slice(lo, hi)
        ids = [idx[(idx >= lo) & (idx < hi)] - lo for idx in (und, gen)]
        args = (x[sl], r[sl], wu, wg, *ids)
        part = _evaluate(mot_fused_add_rmsnorm, args, dy[sl], du[sl], freeze=True)
        for packed, chunk in zip(full[:4], part[:4], strict=True):
            _bits(packed[sl], chunk)
