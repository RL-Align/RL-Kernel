# SPDX-License-Identifier: Apache-2.0
"""Opt-in, first-order QW4-18 CUDA prototype; not registered for dispatch."""

from contextlib import nullcontext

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


def _check_launch(contract, sequences, tokens):
    if max(contract.key_dim, contract.value_dim) > 128:
        raise ValueError("prototype requires K,V <= 128")
    if max(sequences, 1) * contract.num_v_heads > 65535:
        raise ValueError("head/sequence grid exceeds CUDA grid.y limit")
    if tokens > 2**31 - 1:
        raise ValueError("token count exceeds CUDA grid.x limit")


def _check_conv_offsets(boundaries, channels):
    # #919 and #1022 use 64-token tiles, int32 tile indices and width-four
    # partials. #1022 uses the smaller forward channel block (32).
    if channels > 32 * 65535:
        raise ValueError("convolution channels exceed CUDA grid.y limit")
    tiles = sum((b - a + 63) // 64 for a, b in zip(boundaries, boundaries[1:], strict=False))
    if tiles * channels * 4 > 2**31 - 1:
        raise ValueError("convolution weight partials exceed signed 32-bit indexing")


def supports_ordered_replay(dtype, contract, capability, triton_version):
    """The ordered fold matches the validated SM90 reduction tree only here."""
    c = contract
    return (
        dtype in (torch.bfloat16, torch.float32)
        and (c.num_k_heads, c.num_v_heads, c.key_dim, c.value_dim) == (16, 32, 128, 128)
        and capability == (9, 0)
        and triton_version == "3.4.0"
    )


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
            # The explicit row fold mirrors the SM90 Triton 3.4 lowering.
            # Keep the baseline elsewhere until byte parity is established.
            optimized = supports_ordered_replay(
                x.dtype, c, torch.cuda.get_device_capability(x.device), backend.triton.__version__
            )
            grads = backend.backward(
                values[:6],
                values[6:9],
                values[9:],
                dy.contiguous(),
                ds.contiguous(),
                c,
                ctx.interval,
                ordered=optimized,
                midpoint=optimized,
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

    BF16 activations widen to FP32. State and checkpoints must be FP32. Backward treats
    casts as identity, retains FP32 cotangents, and casts returned gradients once.
    Requires explicit policy opt-in. No higher derivatives or CUDA graph capture.
    """
    if gradient_policy != POLICY:
        raise ValueError(f"gradient_policy must explicitly select {POLICY!r}")
    if state.dtype != torch.float32:
        raise ValueError(
            "QW4-18 requires FP32 recurrent state. For a BF16 initial seed, "
            "use qwen4_gdn_training and retain the returned FP32 bank."
        )
    checkpoint_plan((0,), checkpoint_interval)
    if mixed_qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("the experimental backend requires NVIDIA CUDA")
    with torch.cuda.device(mixed_qkv.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("validation does not support CUDA graph capture")
        boundaries = contract.validate(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
        if mixed_qkv.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("only FP32/BF16 activations are supported")
        _check_launch(contract, indices.numel(), mixed_qkv.shape[0])
        offsets, count = checkpoint_plan(boundaries, checkpoint_interval)
        device = mixed_qkv.device
        metadata = [
            torch.tensor(v, dtype=torch.int64, device=device) for v in (boundaries, offsets)
        ]
        tensors = [v.contiguous() for v in (mixed_qkv, a, b, A_log, dt_bias, state)]
        return _GDN.apply(
            *tensors, indices.contiguous(), *metadata, count, contract, checkpoint_interval
        )


def qwen4_gdn_training(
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
    """Start or continue a training sequence with an FP32 recurrent bank.

    A BF16 seed is widened once. Pass the FP32 result directly to later chunks.
    Autograd casts the initial-state gradient back to the seed dtype. This
    entry point does not support per-token BF16 storage.
    """
    if state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("training state must be FP32 or BF16")
    return qwen4_gdn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state.float(),
        indices,
        cu_seqlens,
        contract=contract,
        gradient_policy=gradient_policy,
        checkpoint_interval=checkpoint_interval,
    )


def qwen4_gdn_conv_training(
    projected_qkv,
    weight,
    conv_state,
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
    """Compose QW4-14 depthwise SiLU convolution and QW4-18 training.

    Inputs are local flat q|k|v rows before convolution, with separate a and b.
    Both banks use the same zero-based slots. Return (out, conv_bank, gdn_bank).
    Widen before the convolution and keep both banks and the SiLU output in
    FP32. Only the token output is cast back to the projected activation dtype.
    Pass both banks directly to subsequent chunks to retain boundary gradients.
    Requires the shared causal_conv1d_sequence operator from #919 or #1022.
    """
    if gradient_policy != POLICY:
        raise ValueError(f"gradient_policy must explicitly select {POLICY!r}")
    checkpoint_plan((0,), checkpoint_interval)
    if projected_qkv.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("only FP32/BF16 activations are supported")
    if projected_qkv.ndim != 2:
        raise ValueError("projected_qkv must have shape [tokens, channels]")
    channels = projected_qkv.shape[1]
    if weight.shape not in ((channels, 4), (channels, 1, 4)):
        raise ValueError("Qwen4 convolution weight must be [C,4] or [C,1,4]")
    if state.ndim != 4 or conv_state.shape != (state.shape[0], channels, 3):
        raise ValueError("conv_state must be [slots,C,3] with the same slots as the GDN bank")
    if weight.dtype not in (torch.float32, torch.bfloat16) or conv_state.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError("convolution weight and history must be FP32 or BF16")
    if weight.device != projected_qkv.device or conv_state.device != projected_qkv.device:
        raise ValueError("convolution weight, history and projected_qkv must share a device")
    if projected_qkv.is_cuda:
        with torch.cuda.device(projected_qkv.device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("validation does not support CUDA graph capture")
    boundaries = contract.validate(projected_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
    _check_launch(contract, indices.numel(), projected_qkv.shape[0])
    _check_conv_offsets(boundaries, channels)
    from rl_engine.ops import linear_attn

    convolution = getattr(linear_attn, "causal_conv1d_sequence", None)
    if convolution is None:
        raise RuntimeError("QW4-18 convolution requires causal_conv1d_sequence from #919 or #1022")
    # Both shared convolution kernels address slots as indices + seq.
    indices = indices.contiguous()
    with torch.cuda.device(projected_qkv.device) if projected_qkv.is_cuda else nullcontext():
        mixed, new_conv = convolution(
            projected_qkv.float(),
            weight.float(),
            conv_state.float(),
            indices,
            cu_seqlens,
            activation="silu",
        )
    out, new_state = qwen4_gdn_training(
        mixed,
        a.float(),
        b.float(),
        A_log,
        dt_bias,
        state,
        indices,
        cu_seqlens,
        contract=contract,
        gradient_policy=gradient_policy,
        checkpoint_interval=checkpoint_interval,
    )
    return out.to(projected_qkv.dtype), new_conv, new_state
