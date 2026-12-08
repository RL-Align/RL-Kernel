# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit reverse recurrence for QW4-18 algorithm development on CPU.

Core inputs are normalized/scaled q/k and evaluated decay/beta; raw wrappers
also implement gates and Q/K normalization. FP64 is mathematical, FP32 diagnostic.
No BF16 rounding or CUDA arithmetic contract is implied. The production
GDNContract/forward entry points are unchanged.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.reference.linear_attn.gated_delta_rule import _chunked_sum


class GDNCoreGrads(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    decay: Tensor
    beta: Tensor
    state: Tensor


def _validate(q, k, v, decay, beta, state, indices, cu_seqlens):
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("q/k must be [T,H,K]; v must be [T,HV,V]")
    tokens, heads, key_dim = q.shape
    hv, value_dim = v.shape[1:]
    if min(heads, key_dim, hv, value_dim) <= 0 or hv % heads or v.shape[0] != tokens:
        raise ValueError("positive geometry and HV divisible by H are required")
    if decay.shape != (tokens, hv) or beta.shape != decay.shape:
        raise ValueError("decay/beta must be [T,HV]")
    if state.ndim != 4 or state.shape[1:] != (hv, value_dim, key_dim):
        raise ValueError("state must be [slots,HV,V,K]")
    if q.dtype not in (torch.float32, torch.float64):
        raise ValueError("only FP32/FP64 diagnostic arithmetic is supported")
    for tensor in (q, k, v, decay, beta, state):
        if tensor.device.type != "cpu" or tensor.dtype != q.dtype:
            raise ValueError("all arithmetic tensors must be CPU tensors of the same dtype")
    for tensor in (indices, cu_seqlens):
        if (
            tensor.ndim != 1
            or tensor.device.type != "cpu"
            or tensor.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("indices/boundaries must be CPU integer vectors")
    bounds = cu_seqlens.tolist()
    if (
        not bounds
        or bounds[0] != 0
        or bounds[-1] != tokens
        or any(b < a for a, b in zip(bounds, bounds[1:], strict=False))
    ):
        raise ValueError("boundaries must be nondecreasing and cover [0,T]")
    slots = indices.tolist()
    if (
        len(slots) != len(bounds) - 1
        or len(set(slots)) != len(slots)
        or any(slot < 0 or slot >= state.shape[0] for slot in slots)
    ):
        raise ValueError("one unique valid state slot is required per sequence")
    return bounds, slots


def _step(q, k, v, decay, beta, previous):
    decayed = previous * decay[:, None, None]
    residual = v - (decayed * k[:, None, :]).sum(-1)
    delta = residual * beta[:, None]
    updated = decayed + delta[:, :, None] * k[:, None, :]
    output = (updated * q[:, None, :]).sum(-1)
    return output, (previous, decayed, residual, delta, updated)


def _forward(q, k, v, decay, beta, state, bounds, slots, *, save=True):
    """Save O(T*HV*V*K) intermediates for clarity; not a memory-efficient trainer."""
    hv = v.shape[1]
    head_of = torch.arange(hv) // (hv // q.shape[1])
    out = torch.empty_like(v)
    final = state.clone()
    tape = []
    for slot, start, end in zip(slots, bounds, bounds[1:], strict=False):
        previous = state[slot]
        steps = []
        for token in range(start, end):
            qt, kt = q[token, head_of], k[token, head_of]
            out[token], values = _step(qt, kt, v[token], decay[token], beta[token], previous)
            if save:
                steps.append((token, *values))
            previous = values[-1]
        final[slot] = previous
        tape.append((slot, steps))
    return out, final, tape, head_of


def _checkpoint_tapes(q, k, v, decay, beta, state, bounds, slots, interval):
    """Yield one reverse-ordered segment at a time; retain only boundary states."""
    head_of = torch.arange(v.shape[1]) // (v.shape[1] // q.shape[1])
    for slot, start, end in zip(slots, bounds, bounds[1:], strict=False):
        checkpoints = []
        previous = state[slot]
        for token in range(start, end):
            if (token - start) % interval == 0:
                checkpoints.append((token, previous))
            _, values = _step(
                q[token, head_of], k[token, head_of], v[token], decay[token], beta[token], previous
            )
            previous = values[-1]
        for begin, checkpoint in reversed(checkpoints):
            steps = []
            previous = checkpoint
            for token in range(begin, min(begin + interval, end)):
                _, values = _step(
                    q[token, head_of],
                    k[token, head_of],
                    v[token],
                    decay[token],
                    beta[token],
                    previous,
                )
                steps.append((token, *values))
                previous = values[-1]
            yield slot, steps


@torch.no_grad()
def gdn_core_forward(q, k, v, decay, beta, state, indices, cu_seqlens):
    """Diagnostic forward; q already includes query scale, k is normalized.

    Returns token outputs [T,HV,V] and a complete non-mutated state bank.
    This intentionally does not build an autograd graph: use an independent
    differentiable oracle to validate the explicit backward below.
    """
    bounds, slots = _validate(q, k, v, decay, beta, state, indices, cu_seqlens)
    out, final, _, _ = _forward(q, k, v, decay, beta, state, bounds, slots, save=False)
    return out, final


@torch.no_grad()
def gdn_core_backward(
    q,
    k,
    v,
    decay,
    beta,
    state,
    indices,
    cu_seqlens,
    grad_output,
    grad_final_state,
    *,
    checkpoint_interval: int | None = None,
) -> GDNCoreGrads:
    """Explicit VJP for token outputs AND final state; no autograd calls.

    Empty/unused slots pass final-state cotangents through. Shared Q/K head
    contributions merge in increasing value-head order. Token traversal is
    reverse chronological within each sequence. State and all inputs are read-only.
    """
    bounds, slots = _validate(q, k, v, decay, beta, state, indices, cu_seqlens)
    for grad, like in ((grad_output, v), (grad_final_state, state)):
        if grad.shape != like.shape or grad.dtype != like.dtype or grad.device != like.device:
            raise ValueError("cotangent shape, dtype and device must match its output")
    if checkpoint_interval is not None and (
        type(checkpoint_interval) is not int or checkpoint_interval < 1
    ):
        raise ValueError("checkpoint_interval must be a positive integer or None")
    if checkpoint_interval is None:
        _, _, tape, head_of = _forward(q, k, v, decay, beta, state, bounds, slots)
    else:
        tape = _checkpoint_tapes(q, k, v, decay, beta, state, bounds, slots, checkpoint_interval)
        head_of = torch.arange(v.shape[1]) // (v.shape[1] // q.shape[1])
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    ddecay, dbeta = torch.zeros_like(decay), torch.zeros_like(beta)
    dstate = grad_final_state.clone()
    for slot, steps in tape:
        carry = dstate[slot]
        for token, previous, decayed, residual, delta, updated in reversed(steps):
            qt, kt = q[token, head_of], k[token, head_of]
            dy = grad_output[token]
            dq_heads = (updated * dy[:, :, None]).sum(-2)
            dh = carry + dy[:, :, None] * qt[:, None, :]
            ddelta = (dh * kt[:, None, :]).sum(-1)
            dk_heads = (dh * delta[:, :, None]).sum(-2)
            dresidual = ddelta * beta[token, :, None]
            dbeta[token] = (ddelta * residual).sum(-1)
            dv[token] = dresidual
            ddecayed = dh - dresidual[:, :, None] * kt[:, None, :]
            dk_heads = dk_heads - (decayed * dresidual[:, :, None]).sum(-2)
            ddecay[token] = (ddecayed * previous).sum((-2, -1))
            carry = ddecayed * decay[token, :, None, None]
            for value_head, key_head in enumerate(head_of.tolist()):
                dq[token, key_head] += dq_heads[value_head]
                dk[token, key_head] += dk_heads[value_head]
        dstate[slot] = carry
    return GDNCoreGrads(dq, dk, dv, ddecay, dbeta, dstate)


class GDNRawGrads(NamedTuple):
    mixed_qkv: Tensor
    a: Tensor
    b: Tensor
    A_log: Tensor
    dt_bias: Tensor
    state: Tensor


def _gates(a, b, A_log, dt_bias):
    x = a + dt_bias
    # Avoid exp overflow in the unused softplus branch, including in tests.
    small = x <= 20.0
    exp_x = torch.exp(torch.where(small, x, torch.zeros_like(x)))
    softplus = torch.where(small, torch.log1p(exp_x), x)
    decay = torch.exp(-A_log.exp() * softplus)
    return decay, torch.sigmoid(b), softplus, torch.where(small, exp_x / (1 + exp_x), 1.0)


def _prepare(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens, contract):
    h, hv, kd, vd = (
        contract.num_k_heads,
        contract.num_v_heads,
        contract.key_dim,
        contract.value_dim,
    )
    if mixed_qkv.ndim != 2 or mixed_qkv.shape[1] != 2 * h * kd + hv * vd:
        raise ValueError("mixed_qkv must use the contract's packed q|k|v geometry")
    t = mixed_qkv.shape[0]
    for tensor, shape in ((a, (t, hv)), (b, (t, hv)), (A_log, (hv,)), (dt_bias, (hv,))):
        if tensor.shape != shape or tensor.dtype != mixed_qkv.dtype or tensor.device.type != "cpu":
            raise ValueError("gate tensors must match geometry and input CPU dtype")
    q = mixed_qkv[:, : h * kd].reshape(t, h, kd)
    k = mixed_qkv[:, h * kd : 2 * h * kd].reshape(t, h, kd)
    v = mixed_qkv[:, 2 * h * kd :].reshape(t, hv, vd)
    # Match per-token transcendental call shapes of the existing CPU reference.
    gate_rows = [_gates(a[i], b[i], A_log, dt_bias) for i in range(t)]
    if t:
        decay, beta = (torch.stack([row[j] for row in gate_rows]) for j in (0, 1))
    else:
        decay, beta = a.clone(), b.clone()
    qn, kn = q, k
    if contract.use_qk_l2norm:
        qn = q / torch.sqrt(_chunked_sum(q * q) + 1e-6).unsqueeze(-1)
        kn = k / torch.sqrt(_chunked_sum(k * k) + 1e-6).unsqueeze(-1)
    core = (qn * contract.scale, kn, v, decay, beta, state)
    _validate(*core, indices, cu_seqlens)
    return core, q, k, gate_rows


def _norm_backward(x, grad):
    length = torch.sqrt(_chunked_sum(x * x) + 1e-6).unsqueeze(-1)
    projection = _chunked_sum(grad * x).unsqueeze(-1)
    return grad / length - x * projection / (length * length * length)


@torch.no_grad()
def gdn_raw_forward(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens, *, contract):
    """FP32/FP64 diagnostic forward including normalization and gates."""
    core, _, _, _ = _prepare(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens, contract)
    return gdn_core_forward(*core, indices, cu_seqlens)


@torch.no_grad()
def gdn_raw_backward(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    state,
    indices,
    cu_seqlens,
    grad_output,
    grad_final_state,
    *,
    contract,
    checkpoint_interval: int | None = 32,
) -> GDNRawGrads:
    """Explicit recurrent+gate+QK-norm VJP; no autograd and no BF16 profile.

    Shared A_log/dt_bias contributions accumulate in ascending packed-token order.
    This is reproducible for a fixed order, not canonical across reordered requests
    or microbatches. Convolution/projections/output norm are outside this boundary.
    """
    core, q, k, rows = _prepare(
        mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens, contract
    )
    grad = gdn_core_backward(
        *core,
        indices,
        cu_seqlens,
        grad_output,
        grad_final_state,
        checkpoint_interval=checkpoint_interval,
    )
    dq, dk = grad.q * contract.scale, grad.k
    if contract.use_qk_l2norm:
        dq, dk = _norm_backward(q, dq), _norm_backward(k, dk)
    dqkv = torch.cat((dq.flatten(1), dk.flatten(1), grad.v.flatten(1)), dim=-1)
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    dA, dbias = torch.zeros_like(A_log), torch.zeros_like(dt_bias)
    exponential = A_log.exp()
    for token, (decay, beta, softplus, derivative) in enumerate(rows):
        dz = grad.decay[token] * decay
        da[token] = -dz * exponential * derivative
        db[token] = grad.beta[token] * beta * (1 - beta)
        dA = dA - dz * exponential * softplus
        dbias = dbias + da[token]
    return GDNRawGrads(dqkv, da, db, dA, dbias, grad.state)
