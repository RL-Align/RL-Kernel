# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1539 row 13. A09 changes one BF16 input bit, never the gate."""

import hashlib
import json
from unittest.mock import patch

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.moe.expert_router import expert_router
from rl_engine.reference.moe.expert_router import rlinf_router
from rl_engine.validation.ablation.expert_router import flip_router_input_bit

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="requires NVIDIA CUDA"
)


@pytest.fixture
def fp32_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _tier(dtype, judgment="forward_accuracy"):
    return resolve_tolerance(load_contract(), judgment=judgment, op_class="reduction", dtype=dtype)


def _close(actual, expected, judgment="forward_accuracy"):
    tol = _tier(actual.dtype, judgment)
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol.atol, rtol=tol.rtol)


def _ordered(scores):
    a, b, c, d = scores.unbind(-1)
    return scores / (a + b + c + d + 1e-20).unsqueeze(-1) * 4.0


def _inputs(tokens):
    rng = torch.Generator().manual_seed(1539)

    def sample(*shape, scale=1.0):
        return (torch.randn(shape, generator=rng) * scale).bfloat16().cuda()

    return (
        sample(tokens, 768),
        sample(32, 768, scale=768**-0.5),
        torch.zeros(32, dtype=torch.bfloat16, device="cuda"),
        sample(tokens, 4, scale=96.0),
    )


def _check_choices(actual, logits, bias, ids):
    keys = logits.sigmoid() + bias
    fourth, fifth = keys.topk(5).values[:, 3:].unbind(1)
    tol = _tier(torch.float32)
    near = (fourth - fifth) < tol.atol + tol.rtol * fifth.abs()
    changed = (actual != ids).any(1)
    assert not (changed & ~near).any()
    return near.sum().item(), changed.sum().item()


def _input_gradients(result, x, grad):
    # Observe the actual backward GEMM. Recomputing dz @ w here would miss
    # a premature BF16 cast of dz inside the frozen gate.
    from rl_engine.backends.cuda.moe import expert_router as backend

    gemm = backend._triton_gemm_fp32
    dx_fp32 = None

    def capture_dx(grad_logits, weight):
        nonlocal dx_fp32
        dx_fp32 = gemm(grad_logits, weight)
        return dx_fp32

    with patch.object(backend, "_triton_gemm_fp32", capture_dx):
        dx, dz = torch.autograd.grad(result.weights, (x, result.logits), grad)
    assert dx_fp32 is not None and dx_fp32.dtype == torch.float32
    return dx, dz, dx_fp32


@cuda
@pytest.mark.ws1
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("tokens", [16 * 51, 65536])
def test_rlinf_and_input_gradient(fp32_matmul, biased, tokens):
    x, w, bias, grad = _inputs(tokens)
    if biased:
        bias.copy_(torch.linspace(-0.25, 0.25, 32, device=x.device))
    x.requires_grad_()
    ref_x = x.detach().float().requires_grad_()
    logits, ids, weights = rlinf_router(ref_x, w, bias)
    result = expert_router(x, w, bias)
    _close(result.logits, logits)
    near, changed = _check_choices(result.indices, logits, bias, ids)

    # Strict comparisons include order. Even near a tie, compare the weights
    # and dX for the same selected experts, so a route change cannot mask a bug.
    stable = (result.logits.sigmoid() + bias).argsort(descending=True, stable=True)[:, :4]
    _bits(result.indices, stable)
    selected = result.logits.sigmoid().gather(1, stable)
    _bits(result.weights_fp32, _ordered(selected))
    _bits(result.weights, result.weights_fp32.bfloat16())
    fixed = logits.sigmoid().gather(1, stable)
    reference = fixed / (fixed.sum(1, keepdim=True) + 1e-20) * 4
    _close(result.weights_fp32, reference)
    _close(result.weights, reference)
    dx, dz, dx_fp32 = _input_gradients(result, x, grad)
    expected, ref_dz = torch.autograd.grad(reference, (ref_x, logits), grad.float())
    _close(dz, ref_dz, "gradient_accuracy")
    _close(dx_fp32, expected, "gradient_accuracy")
    _bits(dx, dx_fp32.bfloat16())
    _close(dx, expected, "gradient_accuracy")
    assert torch.isfinite(dx).all() and dx.count_nonzero() and w.grad is bias.grad is None
    native_sum = selected / (selected.sum(1, keepdim=True) + 1e-20) * 4
    # RLinf also enables TF32 at model construction. Keep this comparison
    # separate from the WS1 reference above.
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.no_grad():
        native_logits, native_ids, native = rlinf_router(x, w, bias)
    native_near, native_changed = _check_choices(result.indices, native_logits, bias, native_ids)
    inputs = hashlib.sha256()
    for tensor in (x, w, bias, grad):
        inputs.update(tensor.detach().cpu().view(torch.uint8).numpy())
    print(
        json.dumps(
            dict(
                input_sha256=inputs.hexdigest(),
                max_fp32=(result.weights_fp32 - reference).abs().max().item(),
                sum_only_fp32=(result.weights_fp32 != native_sum).sum().item(),
                sum_only_bf16=(result.weights != native_sum.bfloat16()).sum().item(),
                biased=biased,
                tokens=x.shape[0],
                near_ties=near,
                changed_routes=changed,
                native_tf32_near_ties=native_near,
                native_tf32_changed_routes=native_changed,
                native_tf32_changed_bf16=(result.weights != native.bfloat16()).sum().item(),
                weights=weights.numel(),
                changed_bf16=(result.weights != weights.bfloat16()).sum().item(),
                changed_fp32=(result.weights_fp32 != weights).sum().item(),
                max_dx_fp32=(dx_fp32 - expected).abs().max().item(),
                max_dx=(dx - expected).abs().max().item(),
                dx_rms=expected.square().mean().sqrt().item(),
            )
        )
    )


def _gate(values):
    x = torch.zeros(1, 768, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    w = x.new_zeros(32, 768)
    w[:, 0] = -100
    w[: len(values), 0] = x.new_tensor(values)
    return x, w, x.new_zeros(32)


@cuda
def test_bias_changes_only_selection():
    x, w, bias = _gate([2, 1, 0, -1, -2])
    assert expert_router(x, w, bias).indices.tolist() == [[0, 1, 2, 3]]
    bias[4] = 1
    result = expert_router(x, w, bias)
    assert result.indices.tolist() == [[4, 0, 1, 2]]
    raw = w[[4, 0, 1, 2], 0].float().sigmoid()[None]
    _bits(result.weights_fp32, _ordered(raw))
    bias[4] = 2
    again = expert_router(x, w, bias)
    _bits(again.indices, result.indices)
    _bits(again.weights_fp32, result.weights_fp32)


@cuda
@pytest.mark.parametrize("values", [[20, 24, 21, 23, 25], [-48] * 5, [-100] * 32])
def test_ties_saturation_and_epsilon(values):
    x, w, bias = _gate(values)
    result = expert_router(x, w, bias)
    assert result.indices.tolist() == [[0, 1, 2, 3]]
    _bits(result.weights_fp32, _ordered(w[:4, 0].float().sigmoid()[None]))


@cuda
def test_a09_one_input_bit():
    x, w, bias = _gate([3, 2, 1, -4, -4])
    # -4 + {29, 30} * 2^-22. Rounding logits to BF16 or using
    # exp(x)/(1+exp(x)) for x < 0 hides the change of winner.
    x[0, 1:3] = 1
    w[3, 2] = 29 * 2**-22
    w[4, 1] = 128 * 2**-22
    w[4, 2] = -99 * 2**-22
    assert expert_router(x, w, bias).indices.tolist() == [[0, 1, 2, 3]]
    changed = flip_router_input_bit(x, 0, 1)
    assert expert_router(changed, w, bias).indices.tolist() == [[0, 1, 2, 4]]

    x, w, bias = _gate([-1, -2, -3, -4, -5])
    before = expert_router(x, w, bias)
    after = expert_router(flip_router_input_bit(x, 0, 0), w, bias)
    _bits(before.indices, after.indices)
    assert not torch.equal(before.weights, after.weights)


@cuda
def test_chunks_padding_and_repeats(fp32_matmul):
    x, w, bias, grad = _inputs(16 * 51)
    x.requires_grad_()
    full = expert_router(x, w, bias)
    (dx,) = torch.autograd.grad(full.weights, x, grad)
    torch.backends.cuda.matmul.allow_tf32 = True
    for size in (1, 2, 4, 8, 16):
        for start in range(0, len(x), size * 51):
            sl = slice(start, start + size * 51)
            part = x[sl]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                train = expert_router(part, w, bias)
            with torch.inference_mode():
                rollout = expert_router(part, w, bias)
            for field in ("logits", "indices", "weights_fp32", "weights"):
                expected = getattr(full, field)[sl]
                _bits(getattr(train, field), expected)
                _bits(getattr(rollout, field), expected)
            (actual,) = torch.autograd.grad(train.weights, part, grad[sl])
            _bits(actual, dx[sl])
            for field in ("perm", "inv", "expert_offsets"):
                _bits(getattr(train.plan, field), getattr(rollout.plan, field))
    padded = torch.cat([x[-1:], x, x[:1]]).T.contiguous().T
    other = expert_router(padded, w.T.contiguous().T, bias)
    for field in ("logits", "indices", "weights_fp32", "weights"):
        _bits(getattr(other, field)[1:-1], getattr(full, field))
    (padded_dx,) = torch.autograd.grad(other.weights[1:-1], padded, grad)
    _bits(padded_dx[1:-1], dx)


@cuda
def test_plan_including_empty_and_full_experts():
    x, w, bias, _ = _inputs(73)
    bias[7] = 2
    bias[9] = -2
    result = expert_router(x, w, bias)
    plan = result.plan
    ids = result.indices.flatten()
    rows = torch.arange(ids.numel(), device=x.device)
    _bits(plan.perm[plan.inv.flatten()], rows)
    _bits(plan.token, plan.perm // 4)
    assert plan.expert_offsets.dtype == torch.int32
    offsets = plan.expert_offsets.tolist()
    assert offsets[0] == 0 and offsets[-1] == ids.numel()
    for e in range(32):
        _bits(plan.perm[offsets[e] : offsets[e + 1]], rows[ids == e])
    assert offsets[8] - offsets[7] == len(x) and offsets[10] == offsets[9]


def test_reject_unsupported_requests():
    x = torch.empty(1, 768, dtype=torch.bfloat16)
    w = x.new_empty(32, 768)
    b = x.new_empty(32)
    with pytest.raises(ValueError, match="expert_router"):
        expert_router(x[:, :32], w, b)
    with pytest.raises(ValueError, match="expert_router"):
        expert_router(x, w[:16], b)
    with pytest.raises(TypeError, match="expert_router"):
        expert_router(x, w, b.float())
    with pytest.raises(ValueError, match="frozen"):
        expert_router(x, w.requires_grad_(), b)
    with pytest.raises(RuntimeError, match="expert_router"):
        expert_router(x, w.detach(), b)
