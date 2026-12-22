# SPDX-License-Identifier: Apache-2.0
"""BF16 projection / FP32 blend reference for Inkling 2 Mini cross-pass gates (INK-20).

The released checkpoint has independent rank-64 controllers for attention-Q,
K, V and MoE. TorchTitan calls these attn, k, v and mlp.
This is a reference contract, not a registered CUDA or ROCm kernel.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

STREAMS = ("attn", "k", "v", "mlp")
_RMS_EPS = 1e-6


@dataclass(frozen=True)
class GateWeights:
    down: torch.Tensor  # [rank, 2 * hidden]
    gain: torch.Tensor  # [hidden, rank]
    forget: torch.Tensor  # [hidden, rank]


def _validate_gate(destination: torch.Tensor, message: torch.Tensor, weights: GateWeights) -> None:
    if destination.ndim != 2 or message.shape != destination.shape:
        raise ValueError("destination and message must have matching [tokens, hidden] shape")
    hidden = destination.shape[-1]
    rank = weights.down.shape[0] if weights.down.ndim == 2 else None
    if rank != 64 or weights.down.shape != (64, 2 * hidden):
        raise ValueError("Inkling 2 Mini gate requires rank-64 down projection")
    if weights.gain.shape != (hidden, 64) or weights.forget.shape != (hidden, 64):
        raise ValueError("gate gain/forget must have shape [hidden, 64]")
    if any(
        t.device != destination.device
        for t in (message, weights.down, weights.gain, weights.forget)
    ):
        raise ValueError("gate inputs and weights must share a device")


def blend_cross_pass_message(
    destination: torch.Tensor,
    message: torch.Tensor,
    weights: GateWeights,
) -> torch.Tensor:
    """Match Miles' BF16 controller projections and FP32 output arithmetic.

    (1 - tanh(forget)) * destination + tanh(gain) * message.
    The two inputs are independently RMS-normalized before concatenation,
    and the linear projections execute in BF16 rather than FP32.
    """
    _validate_gate(destination, message, weights)
    pair = torch.stack((destination.float(), message.float()), dim=1)
    normalized = pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + _RMS_EPS)
    projected = F.linear(normalized.flatten(1).to(torch.bfloat16), weights.down.to(torch.bfloat16))
    gain = F.linear(projected, weights.gain.to(torch.bfloat16)).float()
    forget = F.linear(projected, weights.forget.to(torch.bfloat16)).float()
    return (1.0 - torch.tanh(forget)) * destination.float() + torch.tanh(gain) * message.float()


def blend_loop_streams(
    destinations: Mapping[str, torch.Tensor],
    messages: Mapping[str, torch.Tensor],
    controllers: Mapping[str, GateWeights],
) -> dict[str, torch.Tensor]:
    """Apply four independent controllers; never share their weights."""
    expected = set(STREAMS)
    if set(destinations) != expected or set(messages) != expected or set(controllers) != expected:
        raise ValueError("expected exactly attn, k, v and mlp loop streams")
    return {
        name: blend_cross_pass_message(destinations[name], messages[name], controllers[name])
        for name in STREAMS
    }


def blend_cross_pass_message_strict(
    destination: torch.Tensor,
    message: torch.Tensor,
    weights: GateWeights,
) -> torch.Tensor:
    """Batch-invariant INK-56 binding of ``blend_cross_pass_message``.

    CUDA runs one fused Triton kernel (RMS-normalize, rank-64 down projection,
    gain/forget projections, blend) on fixed 64-row tiles with FP32 tensor
    core accumulation and no split-K, so each row is independent of the batch.
    It matches the cuBLAS reference to BF16 GEMM rounding, not bit for bit.
    The backward recomputes the gate GEMMs and reduces weight gradients over
    fixed token chunks (deterministic, no atomics). CPU runs the reference.
    """
    _validate_gate(destination, message, weights)
    if not destination.is_cuda or torch.version.hip is not None:
        return blend_cross_pass_message(destination, message, weights)
    if any(
        t.dtype not in (torch.float32, torch.bfloat16)
        for t in (destination, message, weights.down, weights.gain, weights.forget)
    ):
        raise TypeError("gate inputs and weights must be BF16 or FP32")
    from rl_engine.backends.shared.triton.inkling2 import blend_cross_pass_message_triton

    return blend_cross_pass_message_triton(
        destination, message, weights.down, weights.gain, weights.forget
    )


def blend_loop_streams_strict(
    destinations: Mapping[str, torch.Tensor],
    messages: Mapping[str, torch.Tensor],
    controllers: Mapping[str, GateWeights],
) -> dict[str, torch.Tensor]:
    """``blend_loop_streams`` through the strict per-stream gate."""
    expected = set(STREAMS)
    if set(destinations) != expected or set(messages) != expected or set(controllers) != expected:
        raise ValueError("expected exactly attn, k, v and mlp loop streams")
    return {
        name: blend_cross_pass_message_strict(destinations[name], messages[name], controllers[name])
        for name in STREAMS
    }


def blend_cross_pass_message_rmsnorm_strict(
    destination: torch.Tensor,
    message: torch.Tensor,
    weights: GateWeights,
    rmsnorm_weight: torch.Tensor | None,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Message gate followed by the fixed-tree RMSNorm, fused (INK-56 O3).

    Equals ``inkling_rmsnorm_tree_reference(blend_cross_pass_message_strict(
    destination, message, weights), rmsnorm_weight)`` bit for bit, without
    writing the FP32 blend to the caller. Use it where Miles normalizes the
    controller output (attention input norms, MLP norm). CPU runs the
    reference composition.
    """
    _validate_gate(destination, message, weights)
    if rmsnorm_weight is not None and (
        rmsnorm_weight.shape != (destination.shape[-1],)
        or rmsnorm_weight.device != destination.device
    ):
        raise ValueError("norm weight must be [hidden] on the gate device")
    if not destination.is_cuda or torch.version.hip is not None:
        from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_reference

        blended = blend_cross_pass_message(destination, message, weights)
        return inkling_rmsnorm_tree_reference(blended, rmsnorm_weight, eps=eps, out_dtype=out_dtype)
    from rl_engine.backends.shared.triton.inkling2 import blend_cross_pass_message_triton

    return blend_cross_pass_message_triton(
        destination,
        message,
        weights.down,
        weights.gain,
        weights.forget,
        norm_weight=rmsnorm_weight,
        normalize=True,
        norm_eps=eps,
        out_dtype=out_dtype,
    )


def blend_cross_pass_messages_rmsnorm_strict(
    destinations: Sequence[torch.Tensor],
    messages: Sequence[torch.Tensor],
    weights: Sequence[GateWeights],
    rmsnorm_weights: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, ...]:
    """``blend_cross_pass_message_rmsnorm_strict`` for the attn, K and V gates of a visit.

    Same bits as three calls. On CUDA without gradients the three independent
    gates of a small batch (``X3_MAX_TOKENS`` rows or fewer, as in decode) share each
    launch; otherwise it makes the three calls.
    """
    groups = list(zip(destinations, messages, weights, rmsnorm_weights, strict=True))
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for d, m, w, n in groups for t in (d, m, w.down, w.gain, w.forget, n)
    )
    batched = (
        len(groups) == 3
        and not needs_grad
        and torch.version.hip is None
        and destinations[0].is_cuda
        and destinations[0].shape[0] > 0
        and all(d.shape == destinations[0].shape for d, *_ in groups)
    )
    if batched:
        from rl_engine.backends.shared.triton.inkling2 import X3_MAX_TOKENS

        batched = destinations[0].shape[0] <= X3_MAX_TOKENS
    if not batched:
        return tuple(
            blend_cross_pass_message_rmsnorm_strict(d, m, w, n, eps=eps, out_dtype=out_dtype)
            for d, m, w, n in groups
        )
    for d, m, w, n in groups:
        _validate_gate(d, m, w)
        if n.shape != (d.shape[-1],) or n.device != d.device:
            raise ValueError("norm weight must be [hidden] on the gate device")
    from rl_engine.backends.shared.triton.inkling2 import message_gate_forward_x3

    return message_gate_forward_x3(
        destinations,
        messages,
        [w.down for w in weights],
        [w.gain for w in weights],
        [w.forget for w in weights],
        rmsnorm_weights,
        norm_eps=eps,
        out_dtype=out_dtype,
    )
