# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent autograd oracle for the saved-intermediate FP32 VJP profile.

Activation values round as in the semantic reference, but their gradients remain
FP32 until input boundaries. This is intentionally distinct from native BF16
autograd's intermediate gradient casts. No production CUDA kernel is called.
"""

from math import sqrt

import torch
import torch.nn.functional as F


def rounded(x, dtype):
    return x + (x.to(dtype).to(x.dtype) - x).detach()


class _RoundedSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dtype):
        out = x.sqrt().to(dtype).to(x.dtype)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, dy):
        return dy * 0.5 / ctx.saved_tensors[0], None


class _RoundedSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dtype):
        out = torch.sigmoid(x).to(dtype).to(x.dtype)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, dy):
        out = ctx.saved_tensors[0]
        return dy * out * (1 - out), None


def gate_oracle(key, value, hidden, nk, nq, nc, eps=1e-6):
    dtype = hidden.dtype
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    key, value, hidden, nk, nq, nc = (t.to(wide) for t in (key, value, hidden, nk, nq, nc))

    def norm(x, weight):
        return rounded(
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight), dtype
        )

    k, q = norm(key, nk), norm(hidden, nq)
    product = rounded(k * q, dtype)
    dot = rounded(rounded(product.sum(-1, keepdim=True), dtype) / sqrt(key.shape[-1]), dtype)
    root = _RoundedSqrt.apply(rounded(dot.abs().clamp_min(1e-6), dtype), dtype)
    gate = _RoundedSigmoid.apply(root * dot.sign(), dtype)
    g = rounded(gate * value[:, None], dtype)
    return g.to(dtype), norm(g, nc).to(dtype)


def conv_oracle(x, weight, lengths, dilation=3, state=None):
    dtype = x.dtype
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    reach = (weight.shape[-1] - 1) * dilation
    if state is None:
        state = x.new_zeros((len(lengths), reach, *x.shape[1:]))
    x_wide, weight_wide, state_wide = (t.to(wide) for t in (x, weight, state))
    outputs, histories = [], []
    start = 0
    for request, count in enumerate(lengths):
        history = torch.cat((state_wide[request], x_wide[start : start + count]))
        acc = x.new_zeros((count, *x.shape[1:]), dtype=wide)
        for tap in range(weight.shape[-1]):
            acc = acc + history[tap * dilation : tap * dilation + count] * weight_wide[..., tap]
        outputs.append(F.silu(rounded(acc, dtype)).to(dtype))
        histories.append(history[-reach:].to(dtype) if reach else history[:0].to(dtype))
        start += count
    return torch.cat(outputs), torch.stack(histories)


def assert_same_bits(actual, expected):
    """Arithmetic fixtures must be finite. Payload-copy tests compare raw bits separately."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )
