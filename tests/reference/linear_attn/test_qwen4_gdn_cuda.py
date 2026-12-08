# SPDX-License-Identifier: Apache-2.0
"""Policy oracle and optional GPU qualification; CPU skips are not GPU evidence."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, checkpoint_plan, qwen4_gdn


def rounded_ste(x, dtype):
    return x + (x.to(dtype).float() - x).detach()


def policy_oracle(args, slots, bounds, c):
    """Independent FP32 autograd graph; rounding nodes have identity VJPs."""
    raw, a, b, al, bias, state = args
    x, a, b, al, bias, initial = [v.float() for v in args]
    h, hv, k, v = c.num_k_heads, c.num_v_heads, c.key_dim, c.value_dim
    q, key, value = x.split((h * k, h * k, hv * v), -1)
    q, key, value = q.reshape(-1, h, k), key.reshape(-1, h, k), value.reshape(-1, hv, v)
    if c.use_qk_l2norm:
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q = (q * c.scale).repeat_interleave(hv // h, 1)
    key = key.repeat_interleave(hv // h, 1)
    decay = (-al.exp() * F.softplus(a + bias, threshold=20)).exp()
    beta = b.sigmoid()
    bank, outputs = list(initial.unbind()), []
    for seq, slot in enumerate(slots.tolist()):
        current = bank[slot]
        for t in range(bounds[seq], bounds[seq + 1]):
            decayed = current * decay[t, :, None, None]
            residual = value[t] - torch.einsum("hvk,hk->hv", decayed, key[t])
            updated = decayed + torch.einsum("hv,hk->hvk", residual * beta[t, :, None], key[t])
            outputs.append(torch.einsum("hvk,hk->hv", updated, q[t]))
            current = rounded_ste(updated, state.dtype)
        bank[slot] = current
    out = torch.stack(outputs) if outputs else x.new_empty((0, hv, v))
    return out.to(raw.dtype), torch.stack(bank).to(state.dtype)


def fixture(dtype, state_dtype, geometry=(2, 4, 3, 5), tokens=7):
    h, hv, k, v = geometry
    c = GDNContract(h, hv, k, v, k**-0.5)
    gen = torch.Generator().manual_seed(1818)
    shapes = [(tokens, 2 * h * k + hv * v), (tokens, hv), (tokens, hv), (hv,), (hv,), (4, hv, v, k)]
    dtypes = [dtype, dtype, dtype, torch.float32, torch.float32, state_dtype]
    args = [
        (torch.randn(s, generator=gen) * 0.15).to(d).requires_grad_()
        for s, d in zip(shapes, dtypes, strict=False)
    ]
    return c, args


def test_checkpoint_plan():
    assert checkpoint_plan((0, 0, 5, 7), 3) == ([0, 0, 2], 3)
    assert checkpoint_plan((0,), 32) == ([], 0)


@pytest.mark.parametrize("interval", [0, -1, 65, True, 1.5])
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        checkpoint_plan((0, 3), interval)


def test_rounding_vjp_is_identity():
    x = torch.tensor([1.003, -0.333], requires_grad=True)
    y = rounded_ste(x, torch.bfloat16)
    assert torch.equal(y, x.bfloat16().float())
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_policy_oracle_cpu(dtype, state_dtype):
    c, args = fixture(dtype, state_dtype)
    y, final = policy_oracle(args, torch.tensor([2, 0, 3]), [0, 3, 3, 7], c)
    grads = torch.autograd.grad(y.float().sum() + final.float().sum(), args)
    assert y.dtype == dtype and final.dtype == state_dtype
    assert all(
        g.dtype == x.dtype and torch.isfinite(g).all() for g, x in zip(grads, args, strict=False)
    )
    assert torch.equal(grads[-1][1], torch.ones_like(grads[-1][1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("geometry", [(2, 4, 3, 5), (16, 32, 128, 128)])
def test_cuda_policy_and_replay(dtype, state_dtype, geometry):
    c, cpu = fixture(dtype, state_dtype, geometry, tokens=35)
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 33, 33, 35])
    expected = policy_oracle(cpu, slots, bounds.tolist(), c)
    gen = torch.Generator().manual_seed(19)
    cotangents = [torch.randn(o.shape, generator=gen).to(o.dtype) for o in expected]
    reference_grads = torch.autograd.grad(expected, cpu, cotangents)
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    previous = None
    for interval in (1, 2, 3, 32):
        actual = qwen4_gdn(
            *gpu,
            slots.cuda(),
            bounds,
            contract=c,
            gradient_policy=POLICY,
            checkpoint_interval=interval,
        )
        grads = torch.autograd.grad(actual, gpu, [g.cuda() for g in cotangents])
        results = (*actual, *grads)
        for got, want in zip(results, (*expected, *reference_grads), strict=False):
            # Initial qualification envelope, not an upstream bitwise contract.
            tol = 0.02 if want.dtype == torch.bfloat16 or state_dtype == torch.bfloat16 else 2e-4
            torch.testing.assert_close(got.cpu(), want, atol=tol, rtol=tol)
        if previous is not None:
            assert all(torch.equal(x, y) for x, y in zip(results, previous, strict=False))
        previous = [x.detach().clone() for x in results]
    assert all(torch.equal(x.detach().cpu(), y.detach()) for x, y in zip(gpu, cpu, strict=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("sequences", [0, 2])
def test_cuda_empty(sequences):
    c, cpu = fixture(torch.bfloat16, torch.bfloat16, tokens=0)
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    out, final = qwen4_gdn(
        *gpu,
        torch.arange(sequences, device="cuda"),
        torch.zeros(sequences + 1, dtype=torch.int64),
        contract=c,
        gradient_policy=POLICY,
    )
    assert out.shape == (0, 4, 5)
    assert torch.equal(final, gpu[-1])
    grads = torch.autograd.grad(final.sum(), gpu)
    assert all(torch.count_nonzero(g) == 0 for g in grads[:-1])
    assert torch.equal(grads[-1], torch.ones_like(gpu[-1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("target", [0, 1])
def test_cuda_single_output_and_repeat(target):
    from dataclasses import replace

    c, cpu = fixture(torch.float32, torch.float32)
    c = replace(c, use_qk_l2norm=False)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 7])
    expected = policy_oracle(cpu, slots, bounds.tolist(), c)
    ref = torch.autograd.grad(expected[target].sum(), cpu)
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    actual = qwen4_gdn(*gpu, slots.cuda(), bounds, contract=c, gradient_policy=POLICY)
    first = torch.autograd.grad(actual[target].sum(), gpu, retain_graph=True)
    second = torch.autograd.grad(actual[target].sum(), gpu)
    for got, repeat, want in zip(first, second, ref, strict=True):
        assert torch.equal(got, repeat)
        torch.testing.assert_close(got.cpu(), want, atol=2e-4, rtol=2e-4)
