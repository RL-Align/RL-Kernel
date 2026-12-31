# SPDX-License-Identifier: Apache-2.0
"""Shared packed GDN CPU oracle and WS1 comparisons."""

import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.gdn import GDNContract

WS1 = load_contract()


def assert_bits(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    left = x.detach().contiguous().reshape(-1).view(torch.uint8)
    right = y.detach().contiguous().reshape(-1).view(torch.uint8)
    differences = (left != right).sum().item()
    assert not differences, f"{differences}/{left.numel()} bytes differ"


def fp32_reference(args, slots, bounds, c, cotangents):
    # Training widens a BF16 seed once and stores FP32 states and checkpoints.
    # Per-token BF16 rounding belongs only to the separate drift diagnostic.
    # CPU only: no CUDA TF32 path. Quantization precedes widening and leaf creation.
    assert all(x.device.type == "cpu" for x in args)
    with torch.autocast("cpu", enabled=False):
        leaves = [x.detach().float().requires_grad_() for x in args]
        outputs = policy_oracle(leaves, slots, bounds, c, round_intermediate=False)
        grads = torch.autograd.grad(outputs, leaves, [g.float() for g in cotangents])
    return (*outputs, *grads)


def accuracy(name, actual, expected, *, gradient):
    assert actual.shape == expected.shape and expected.dtype == torch.float32
    judgment = "gradient_accuracy" if gradient else "forward_accuracy"
    spec = resolve_tolerance(WS1, judgment=judgment, op_class="attention", dtype=actual.dtype)
    got = actual.detach().cpu().float()
    ref = expected.detach()
    error = (got - ref).abs()
    invalid = ~(torch.isfinite(got) & torch.isfinite(ref))
    violations = invalid | (error > spec.atol + spec.rtol * ref.abs())
    relative = error.double() / ref.double().abs().clamp_min(torch.finfo(torch.float32).tiny)
    return dict(
        name=name,
        dtype=str(actual.dtype),
        judgment=judgment,
        atol=spec.atol,
        rtol=spec.rtol,
        count=got.numel(),
        violations=int(violations.sum()),
        max_abs=error.max().item(),
        max_relative=relative.max().item(),
    )


def rounded_ste(x, dtype):
    return x + (x.to(dtype).float() - x).detach()


def policy_oracle(args, slots, bounds, c, *, round_intermediate=True):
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
    exp_al = al.exp()
    bank, outputs = list(initial.unbind()), []
    for seq, slot in enumerate(slots.tolist()):
        current = bank[slot]
        for t in range(bounds[seq], bounds[seq + 1]):
            # CPU vector/scalar math can change with the packed length. Keep
            # gate shapes fixed across request isolation and permutations.
            decay = (-exp_al * F.softplus(a[t] + bias, threshold=20)).exp()
            beta = b[t].sigmoid()
            decayed = current * decay[:, None, None]
            residual = value[t] - torch.einsum("hvk,hk->hv", decayed, key[t])
            updated = decayed + torch.einsum("hv,hk->hvk", residual * beta[:, None], key[t])
            outputs.append(torch.einsum("hvk,hk->hv", updated, q[t]))
            current = rounded_ste(updated, state.dtype) if round_intermediate else updated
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
        for s, d in zip(shapes, dtypes, strict=True)
    ]
    return c, args
