# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Differentiable PyTorch oracles for the Nemotron-3 mixer boundary."""

import torch
import torch.nn.functional as F


def _conv_silu(padded, weight, bias, t):
    pre = bias
    for k in range(4):
        pre = pre + padded[:, :, k : k + t].transpose(1, 2) * weight[:, k]
    return F.silu(pre)


def _bf16_store(value, rounded):
    # Respect the storage rounding in forward. Keep the mathematical adjoint
    # in the oracle dtype until the gradient reaches the original input.
    return value + (rounded.bfloat16().to(value.dtype) - value).detach()


def _recurrence(x, b, c, delta, rate, state):
    outputs = []
    for t in range(x.size(1)):
        step = delta[:, t, :, None, None]
        decay = torch.exp(step * rate[None, :, None, None])
        state = state * decay + step * x[:, t, :, :, None] * b[:, t, :, None, :]
        outputs.append((state * c[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1), state


def _chunked(x, b, c, delta, rate, state):
    outputs = []
    for i in range(0, x.size(1), 128):
        q, k, u, dt = (v[:, i : i + 128].transpose(1, 2) for v in (c, b, x, delta))
        increments = dt * rate[:, None]
        a = increments.cumsum(-1)
        times = torch.arange(a.size(-1), device=a.device)
        mask = times[None, :] > times[:, None]
        # Accumulate each interval directly from its start. Subtracting
        # rounded prefixes can discard a short suffix after a large decay.
        active = times[:, None] > times[None, :]
        intervals = torch.where(active, increments[..., None], 0.0).cumsum(-2)
        decay = intervals.masked_fill(mask, -torch.inf).exp()
        ux = dt[..., None] * u
        inner = ((q @ k.transpose(-2, -1)) * decay) @ ux
        incoming = (q @ state.transpose(-2, -1)) * a.exp()[..., None]
        outputs.append((inner + incoming).transpose(1, 2))
        weighted = k * decay[..., -1, :, None]
        state = state * a[..., -1, None, None].exp() + ux.transpose(-2, -1) @ weighted
    return torch.cat(outputs, dim=1), state


def reference_mamba2_ssd(
    z,
    xbc,
    dt,
    conv_weight,
    conv_bias,
    dt_bias,
    a_log,
    d,
    norm_weight,
    initial_ssm_state=None,
    initial_conv_state=None,
    *,
    dtype=torch.float64,
    algorithm="recurrence",
    fp32_conv_store=False,
):
    """Return unrounded output, SSM state and three pre-convolution samples.

    For high-precision gradient audits use FP32 or FP64 leaf inputs. The two
    algorithms implement the recurrence and its block-triangular expansion.
    By default the pre-store activation uses the oracle dtype. To isolate
    rounding at the BF16 handoff, fp32_conv_store=True evaluates its stored
    value independently in FP32 and keeps the adjoint in the oracle dtype.
    """
    if dtype not in (torch.float64, torch.float32):
        raise ValueError("expected an FP64 or FP32 oracle")
    if z.is_cuda and dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("disable TF32 for reference calculations")
    if algorithm not in ("recurrence", "chunked"):
        raise ValueError("unknown reference algorithm")
    batch, t, h = dt.shape
    channels = xbc.size(-1)
    with torch.autocast(z.device.type, enabled=False):
        z, xbc, dt, w, bias, db, log, skip, gamma = [
            v.to(dtype)
            for v in (z, xbc, dt, conv_weight, conv_bias, dt_bias, a_log, d, norm_weight)
        ]
        state = (
            z.new_zeros((batch, h, 64, 128))
            if initial_ssm_state is None
            else initial_ssm_state.to(dtype)
        )
        hist = (
            z.new_zeros((batch, channels, 3))
            if initial_conv_state is None
            else initial_conv_state.to(dtype)
        )
        padded = torch.cat((hist, xbc.transpose(1, 2)), dim=2)
        weight = w.reshape(channels, 4)
        activated = _conv_silu(padded, weight, bias, t)
        rounded = activated
        if fp32_conv_store and dtype == torch.float64:
            with torch.no_grad():
                rounded = _conv_silu(padded.float(), weight.float(), bias.float(), t)
        mixed = _bf16_store(activated, rounded)
        x, b, c = mixed.split([h * 64, h * 16, h * 16], dim=-1)
        x = x.reshape(batch, t, h, 64)
        b, c = [v.reshape(batch, t, h // 8, 128).repeat_interleave(8, dim=2) for v in (b, c)]
        delta = F.softplus(dt + db, threshold=20)
        scan = _recurrence if algorithm == "recurrence" else _chunked
        y, state = scan(x, b, c, delta, -log.exp(), state)
        y = (y + x * skip[:, None]).flatten(2)
        u = (y * F.silu(z)).reshape(batch, t, -1, 512)
        normed = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1.0e-5)
        return normed.flatten(2) * gamma, state, padded[:, :, -3:]
