# SPDX-License-Identifier: Apache-2.0
"""Opt-in, first-order QW4-18 CUDA prototype; not registered for dispatch."""

import torch
from torch.autograd.function import once_differentiable

POLICY = "experimental_fp32_vjp_ste_v1"


def checkpoint_plan(boundaries, interval):
    """Return offsets and snapshot count, including empty packed sequences."""
    if isinstance(interval, bool) or not isinstance(interval, int) or not 1 <= interval <= 64:
        raise ValueError("checkpoint_interval must be an integer in [1, 64]")
    if (
        not boundaries
        or boundaries[0] != 0
        or any(b < a for a, b in zip(boundaries, boundaries[1:], strict=False))
    ):
        raise ValueError("boundaries must start at zero and be nondecreasing")
    offsets, count = [], 0
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        offsets.append(count)
        count += (end - start + interval - 1) // interval
    return offsets, count


class _GDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, al, bias, state, slots, bounds, offsets, count, contract, interval):
        from rl_engine.backends.shared.triton.linear_attn import qwen4_gdn_backward as backend

        tensors = (x, a, b, al, bias, state)
        with torch.cuda.device(x.device):
            out, final, saved = backend.forward(
                tensors, slots, bounds, offsets, count, contract, interval
            )
        ctx.save_for_backward(*tensors, slots, bounds, offsets, *saved)
        ctx.contract, ctx.interval = contract, interval
        ctx.set_materialize_grads(False)
        return out, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, ds):
        from rl_engine.backends.shared.triton.linear_attn import qwen4_gdn_backward as backend

        values = ctx.saved_tensors
        x, _, _, _, _, state = values[:6]
        c = ctx.contract
        if dy is None:
            dy = x.new_zeros((x.shape[0], c.num_v_heads, c.value_dim))
        if ds is None:
            ds = torch.zeros_like(state)
        with torch.cuda.device(x.device):
            grads = backend.backward(
                values[:6],
                values[6:9],
                values[9:],
                dy.contiguous(),
                ds.contiguous(),
                c,
                ctx.interval,
            )
        return (*grads, None, None, None, None, None, None)


def qwen4_gdn(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    state,
    indices,
    cu_seqlens,
    *,
    contract,
    gradient_policy,
    checkpoint_interval=32,
):
    """Return output and new state with an experimental FP32/STE backward.

    BF16 inputs widen to FP32; state rounds after each token. Backward treats
    casts as identity, retains FP32 cotangents, and casts returned gradients once.
    Requires explicit policy opt-in. No higher derivatives or CUDA graph capture.
    """
    if gradient_policy != POLICY:
        raise ValueError(f"gradient_policy must explicitly select {POLICY!r}")
    checkpoint_plan((0,), checkpoint_interval)
    if mixed_qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("the experimental backend requires NVIDIA CUDA")
    with torch.cuda.device(mixed_qkv.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("validation does not support CUDA graph capture")
        boundaries = contract.validate(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
        if mixed_qkv.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("only FP32/BF16 activations are supported")
        if max(contract.key_dim, contract.value_dim) > 128:
            raise ValueError("prototype requires K,V <= 128")
        if max(indices.numel() * contract.num_v_heads, contract.num_v_heads) > 65535:
            raise ValueError("head/sequence grid exceeds CUDA grid.y limit")
        offsets, count = checkpoint_plan(boundaries, checkpoint_interval)
        device = mixed_qkv.device
        metadata = [
            torch.tensor(v, dtype=torch.int64, device=device) for v in (boundaries, offsets)
        ]
        tensors = [v.contiguous() for v in (mixed_qkv, a, b, A_log, dt_bias, state)]
        return _GDN.apply(
            *tensors, indices.contiguous(), *metadata, count, contract, checkpoint_interval
        )
