# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA kernels for the frozen 32-expert gate (RFC #1539, row 13)."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32


@triton.jit
def _sigmoid(x):
    # Rewriting the quotient for x < 0 changes the last bit near a tie.
    return libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _denominator(scores):
    return scores[0] + scores[1] + scores[2] + scores[3] + 1e-20


@triton.jit
def _route(Logits, Bias, Ids, Weights):
    row = tl.program_id(0)
    expert = tl.arange(0, 32)
    logits = tl.load(Logits + 32 * row + expert)
    scores = _sigmoid(logits)
    keys = scores + tl.load(Bias + expert).to(tl.float32)
    selected = ()
    for slot in tl.static_range(4):
        winner = tl.argmax(keys, axis=0, tie_break_left=True)
        tl.store(Ids + 4 * row + slot, winner)
        selected += (tl.max(tl.where(expert == winner, scores, 0.0), axis=0),)
        keys = tl.where(expert == winner, -float("inf"), keys)

    denom = _denominator(selected)
    for slot in tl.static_range(4):
        tl.store(Weights + 4 * row + slot, libdevice.div_rn(selected[slot], denom) * 4.0)


@triton.jit
def _route_backward(Logits, Ids, DWeights, DLogits):
    row = tl.program_id(0)
    expert = tl.arange(0, 32)
    # Only four scores participate. Accumulate the derivative through the
    # common denominator in slot order, then apply the sigmoid derivative.
    scores = ()
    grads = ()
    indices = ()
    for slot in tl.static_range(4):
        idx = tl.load(Ids + 4 * row + slot)
        indices += (idx,)
        z = tl.load(Logits + 32 * row + idx)
        scores += (_sigmoid(z),)
        grads += (tl.load(DWeights + 4 * row + slot) * 4.0,)
    denom = _denominator(scores)
    common = 0.0
    for slot in tl.static_range(4):
        common += grads[slot] * libdevice.div_rn(scores[slot], denom)
    dz = tl.full((32,), 0.0, tl.float32)
    for slot in tl.static_range(4):
        ds = libdevice.div_rn(grads[slot] - common, denom)
        dz = tl.where(expert == indices[slot], ds * scores[slot] * (1.0 - scores[slot]), dz)
    tl.store(DLogits + 32 * row + expert, dz)


class _FrozenGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(weight)
        return _triton_gemm_fp32(hidden, weight.T)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logits):
        (weight,) = ctx.saved_tensors
        with torch.cuda.device(weight.device):
            # Cast before GEMM to avoid reduced FP32 x BF16 precision on SM100 (Triton 3.7.1).
            return _triton_gemm_fp32(grad_logits, weight.float()).bfloat16(), None


class _Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias):
        ids = torch.empty((logits.shape[0], 4), device=logits.device, dtype=torch.int64)
        weights = torch.empty_like(ids, dtype=torch.float32)
        _route[(logits.shape[0],)](logits, bias, ids, weights, num_warps=1)
        ctx.save_for_backward(logits, ids)
        return ids, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_ids, grad_weights):
        logits, ids = ctx.saved_tensors
        grad_logits = torch.empty_like(logits)
        with torch.cuda.device(logits.device):
            _route_backward[(logits.shape[0],)](
                logits, ids, grad_weights.contiguous(), grad_logits, num_warps=1
            )
        return grad_logits, None


def route(hidden, weight, bias):
    with torch.cuda.device(hidden.device):
        logits = _FrozenGate.apply(hidden, weight)
        ids, weights = _Select.apply(logits, bias.contiguous())
        return logits, ids, weights
