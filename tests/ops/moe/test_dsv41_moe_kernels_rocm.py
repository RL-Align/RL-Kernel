# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 MoE Triton kernels (ROCm backend) against the CUDA release's goldens, byte for byte.

The kernels are plain Triton and run on any GPU; on a ROCm host they are the production
path, on a CUDA host this file checks them before they reach an MI300X.
"""

import pytest
import torch

from rl_engine.backends.rocm.gemm import dsv41_bf16_linear as lin
from rl_engine.backends.rocm.moe import dsv41_router as router
from rl_engine.backends.rocm.moe.dsv41_mxfp8_act_quant import (
    mxfp8_act_quant_forward,
    mxfp8_act_quant_fwd_triton,
)
from rl_engine.backends.rocm.moe.dsv41_route_plan import (
    build_plan_triton,
    combine_triton,
    dispatch_backward_triton,
    slot_sum_triton,
)
from rl_engine.backends.rocm.moe.dsv41_swiglu import (
    silu_and_mul_clamp_backward_triton,
    silu_and_mul_clamp_triton,
)
from rl_engine.moe.mx_format import mx_quantize
from rl_engine.reference.activation import silu_and_mul_clamp as golden_swiglu
from rl_engine.reference.gemm import dsv41_mxfp8 as golden_mxfp8
from rl_engine.reference.moe import dsv41_route_plan as golden_plan
from rl_engine.reference.moe import dsv41_router as golden_router

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (ROCm or CUDA)")
DEV = "cuda"


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.dtype.itemsize == 1:
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.dtype.itemsize]
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _logits(t: int, e: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(t, e, device=DEV, generator=g) * 3
    x[0, :12] = 1.0  # exact ties
    x[1, 7] = float("nan")
    x[2] = -40.0  # tiny scores
    x[3, :6] = 60.0  # softplus in its linear regime
    return x


# --------------------------------------------------------------------------- router
@pytest.mark.parametrize("t", [1, 16, 17, 129])
@pytest.mark.parametrize("e", [8, 384])
def test_route_topk_matches_golden(t, e):
    logits = _logits(max(t, 4), e)[:t].contiguous()
    bias = torch.randn(e, device=DEV) * 0.1
    bias[: e // 4] = 0.0
    w, ids = router.route_topk_triton(logits, bias, 1.5)
    gw, gids = golden_router.route_topk(logits, bias, 1.5)
    assert torch.equal(ids, gids)
    assert bits_equal(w, gw)


def test_route_topk_ties_pick_smallest_id():
    logits = torch.zeros(4, 384, device=DEV)
    bias = torch.zeros(384, device=DEV)
    _, ids = router.route_topk_triton(logits, bias, 1.5)
    assert ids.tolist() == [[0, 1, 2, 3, 4, 5]] * 4


def test_route_topk_bias_selects_but_does_not_weight():
    logits = torch.randn(8, 384, device=DEV)
    bias = torch.zeros(384, device=DEV)
    bias[100:106] = 50.0
    w, ids = router.route_topk_triton(logits, bias, 1.5)
    assert sorted(ids[0].tolist()) == list(range(100, 106))
    s = golden_router.sqrt_softplus(logits.gather(1, ids.long()))
    assert torch.allclose(w, s / s.sum(1, keepdim=True) * 1.5, rtol=1e-6)


def test_hash_route_matches_golden():
    logits = _logits(33, 384)
    table = torch.randint(0, 384, (1000, 6), device=DEV, dtype=torch.int32)
    tokens = torch.randint(0, 1000, (33,), device=DEV)
    w, ids = router.route_topk_triton(logits, None, 1.5, input_ids=tokens, tid2eid=table)
    gw, gids = golden_router.route_topk(logits, None, 1.5, input_ids=tokens, tid2eid=table)
    assert torch.equal(ids, gids) and bits_equal(w, gw)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_route_backward_matches_golden(out_dtype):
    logits = _logits(65, 384)
    bias = torch.randn(384, device=DEV) * 0.1
    _, ids = router.route_topk_triton(logits, bias, 1.5)
    dw = torch.randn(65, 6, device=DEV)
    dw[5] = 0.0
    gate = (torch.randn(384, 640, device=DEV) * 0.02).bfloat16()
    dsel = router.route_backward_logits_triton(logits, ids, dw, 1.5)
    assert bits_equal(dsel, golden_router.route_backward_logits(logits, ids, dw, 1.5))
    dx = router.route_backward_dx_triton(logits, ids, dw, gate, 1.5, out_dtype)
    assert bits_equal(dx, golden_router.route_backward_dx(logits, ids, dw, gate, 1.5, out_dtype))


def test_router_rejects_bad_inputs():
    with pytest.raises(TypeError):
        router.route_topk_triton(torch.zeros(2, 8, device=DEV, dtype=torch.float16), None, 1.5)
    with pytest.raises(ValueError):
        router.route_topk_triton(torch.zeros(2, 8, device=DEV), None, 1.5)
    with pytest.raises(ValueError):
        router.route_topk_triton(torch.zeros(2, 4, device=DEV), torch.zeros(4, device=DEV), 1.5)


# --------------------------------------------------------------------------- route plan
def _ids(t: int, e: int, seed: int = 0) -> torch.Tensor:
    if t == 0:
        return torch.empty(0, 6, dtype=torch.int32, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.stack([torch.randperm(e, generator=g)[:6] for _ in range(t)]).int()
    if t > 8:
        ids[: t // 3] = ids[0]  # crowd one set of experts (empty experts elsewhere)
    return ids.to(DEV)


@pytest.mark.parametrize("t", [0, 1, 16, 17, 300, 1100])
@pytest.mark.parametrize("e", [16, 384])
def test_build_plan_matches_golden(t, e):
    ids = _ids(t, e)
    plan = build_plan_triton(ids, e)
    gold = golden_plan.build_plan(ids, e)
    assert torch.equal(plan.perm, gold.perm)
    assert torch.equal(plan.inv, gold.inv)
    assert torch.equal(plan.expert_offsets, gold.expert_offsets)
    assert torch.equal(plan.token, gold.perm // 6)


@pytest.mark.parametrize("hidden", [256, 5120 + 32])
def test_slot_sum_matches_golden(hidden):
    t = 37
    plan = build_plan_triton(_ids(t, 16), 16)
    rows = torch.randn(t * 6, hidden, device=DEV).bfloat16()
    shared = torch.randn(t, hidden, device=DEV).bfloat16()
    res = torch.randn(t, hidden, device=DEV).bfloat16()
    out = combine_triton(rows, plan, shared, res)
    assert bits_equal(out, golden_plan.combine(rows, plan, shared, res))
    assert bits_equal(
        combine_triton(rows, plan, None, None), golden_plan.combine(rows, plan, None, None)
    )
    dxr = torch.randn(t * 6, hidden, device=DEV)
    dxs = torch.randn(t, hidden, device=DEV)
    assert bits_equal(
        dispatch_backward_triton(dxr, plan, dxs), golden_plan.dispatch_backward(dxr, plan, dxs)
    )
    assert bits_equal(
        slot_sum_triton(dxr, plan, None, None, torch.bfloat16),
        golden_plan.slot_sum(dxr, plan, None, None, torch.bfloat16),
    )


# --------------------------------------------------------------------------- MXFP8 act quant
@pytest.mark.parametrize("rows", [1, 17, 300])
def test_act_quant_matches_mx_quantize(rows):
    g = torch.Generator(device=DEV).manual_seed(rows)
    x = torch.randn(rows, 512, device=DEV, generator=g) * torch.logspace(-6, 6, 512, device=DEV)
    x = x.bfloat16()
    x[0, :32] = 0.0
    q = mxfp8_act_quant_fwd_triton(x)
    gq = mx_quantize(x, "e4m3")
    assert torch.equal(q.codes, gq.codes) and torch.equal(q.scales, gq.scales)


def test_act_quant_flags_nonfinite():
    x = torch.randn(8, 64, device=DEV).bfloat16()
    assert int(mxfp8_act_quant_forward(x)[2].item()) == 0
    x[3, 5] = float("nan")
    assert int(mxfp8_act_quant_forward(x)[2].item()) == 1
    with pytest.raises(ValueError):
        mxfp8_act_quant_fwd_triton(x)
    x[3, 5] = float("inf")
    assert int(mxfp8_act_quant_forward(x)[2].item()) == 1
    assert int(mxfp8_act_quant_forward(x, check_finite=False)[2].item()) == 0


# --------------------------------------------------------------------------- shared SwiGLU
def test_swiglu_matches_golden():
    z = (torch.randn(129, 2 * 1152, device=DEV) * 6).bfloat16()
    z[0, 0] = float("nan")
    z[1, 1152 + 3] = float("nan")
    z[2, :8] = 10.0
    z[3, 1152 : 1152 + 8] = -10.0
    h = silu_and_mul_clamp_triton(z)
    assert bits_equal(h, golden_swiglu.silu_and_mul_clamp(z))
    dh = torch.randn(129, 1152, device=DEV).bfloat16()
    dz = silu_and_mul_clamp_backward_triton(dh, z)
    assert bits_equal(dz, golden_swiglu.silu_and_mul_clamp_backward(dh, z))


# --------------------------------------------------------------------------- BF16 linear
def test_fake_quant_matches_golden():
    x = (torch.randn(33, 5120, device=DEV) * torch.logspace(-5, 5, 5120, device=DEV)).bfloat16()
    x[0, :32] = 0.0
    assert bits_equal(lin.mxfp8_fake_quant(x), golden_mxfp8.mxfp8_fake_quant(x))


def test_mxfp8_dequant_is_exact_and_fail_closed():
    w = torch.randn(70, 96, device=DEV)
    q, s = golden_mxfp8.mxfp8_quantize(w)
    deq = lin.mxfp8_dequant(q, s)
    assert bits_equal(deq, golden_mxfp8.mxfp8_dequant(q, s))
    bad = s.view(torch.uint8).clone()
    bad[0, 0] = 255
    with pytest.raises(ValueError):
        lin.mxfp8_dequant(q, bad.view(torch.float8_e8m0fnu))


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_gemm_is_batch_invariant(out_dtype):
    w = (torch.randn(384, 5120, device=DEV) * 0.02).bfloat16()
    x = torch.randn(130, 5120, device=DEV).bfloat16()
    full = lin.gemm(x, w, out_dtype=out_dtype)
    for lo, hi in ((0, 1), (5, 21), (64, 130), (129, 130)):
        assert bits_equal(lin.gemm(x[lo:hi], w, out_dtype=out_dtype), full[lo:hi])
    ref = x.float() @ w.float().t()
    assert torch.allclose(full.float(), ref, rtol=2e-2, atol=2e-2)


def test_bf16_linear_forward_and_dx():
    w = (torch.randn(4608, 5120, device=DEV) * 0.02).bfloat16()
    layer = lin.Bf16Linear(w, act_quant=True)
    x = torch.randn(17, 5120, device=DEV).bfloat16()
    y = layer(x)
    ref = lin.gemm(golden_mxfp8.mxfp8_fake_quant(x), w, out_dtype=torch.bfloat16)
    assert bits_equal(y, ref)
    assert bits_equal(layer(x[3:4]), y[3:4])
    dy = torch.randn(17, 4608, device=DEV).bfloat16()
    dx = layer.backward_dx(dy)
    assert torch.allclose(dx.float(), dy.float() @ w.float(), rtol=2e-2, atol=2e-2)
    assert bits_equal(layer.backward_dx(dy[9:10]), dx[9:10])
