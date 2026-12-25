# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 full-width Q/K RMSNorm, attention and head gate (RFC #1208 row 11).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``Attention.forward`` and ``PytorchAttention`` in ``ltx_core/model/transformer/attention.py``.
The tensor operations keep the reference's order and dtypes, because both change bits.

Q and K are normalized over the full projected width, before they are split into heads. The three
functions stay separate because the caller applies RoPE between the norm and the attention.

Each one has a WS1 tier (``docs/contracts/ws1-numerical-precision-standard.md``) on the inputs that
it receives, for its value and its gradients:

- ``projected_rms_norm`` is a *reduction*;
- ``head_attention`` is *attention*. The approved BF16 kernels, which the reference runs too, can
  miss that tier for each of the three gradients, also if Q and K are independent. No class of
  inputs is known to be safe; the tests name the inputs for which they hold the tier;
- ``head_gate`` is *elementwise*, but the gradient of a logit is a *reduction* over its head. In
  BF16 that gradient can miss its tier from a mean logit of about 3, because the rounded sigmoid is
  then close to 1.

Only types, shapes, dtypes, devices and the range of ``eps`` are checked. NaN propagates, and the
ledger and the comparator find it. So does Inf, except in a gate logit, where it gives a gate of 0
or 2, and as ``-Inf`` in a mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


class AttentionInputError(ValueError):
    """Raised when an input does not fit the head layout."""


@dataclass(frozen=True)
class HeadLayout:
    """The heads of one attention site. The caller takes them from the checkpoint header.

    Swapped values have the same width, so only ``head_gate`` rejects them.
    """

    heads: int
    dim_head: int

    @property
    def width(self) -> int:
        return self.heads * self.dim_head


VIDEO_HEADS = HeadLayout(32, 128)
AUDIO_HEADS = HeadLayout(32, 64)  # also of both audio-video directions


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AttentionInputError(message)


def _require_tensor(value: object, name: str) -> None:
    _require(
        isinstance(value, torch.Tensor), f"{name} must be a tensor, got {type(value).__name__}"
    )


def _require_projected(x: torch.Tensor, name: str, heads: HeadLayout) -> None:
    _require_tensor(x, name)
    _require(
        x.ndim == 3 and x.shape[-1] == heads.width and x.numel() > 0 and x.is_floating_point(),
        f"{name} must be a floating-point [B, T, {heads.width}] tensor with all heads together, "
        f"got {x.dtype} {tuple(x.shape)}",
    )


def _same_kind(x: torch.Tensor, reference: torch.Tensor) -> bool:
    return x.dtype == reference.dtype and x.device == reference.device


def projected_rms_norm(
    projected: torch.Tensor, weight: torch.Tensor, heads: HeadLayout, *, eps: float
) -> torch.Tensor:
    """Normalize projected Q or K over all heads together, then scale it by ``weight``.

    ``eps`` is the ``norm_eps`` of the checkpoint header. It is added to the mean square.

    A weight of another dtype is rejected, because PyTorch would leave the fused kernel.

    Not checked: whether ``weight`` and ``eps`` belong to this site and block, and whether the Q and
    K weights are swapped. Rows 12 to 16 compare their calls with the pinned module.
    """
    _require_projected(projected, "projected", heads)
    _require_tensor(weight, "weight")
    _require(
        weight.shape == (heads.width,) and _same_kind(weight, projected),
        f"weight must be {projected.dtype} [{heads.width}] on {projected.device}, "
        f"got {weight.dtype} {tuple(weight.shape)} on {weight.device}",
    )
    _require(
        isinstance(eps, float) and 0 < eps < 1, f"eps must be a float between 0 and 1, got {eps!r}"
    )
    return F.rms_norm(projected, (heads.width,), weight, eps)


def head_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: HeadLayout,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend with normalized Q and K. All tensors are ``[B, T, width]``, also the result.

    ``mask`` is added to the scores: ``[Tq, Tk]``, ``[B, Tq, Tk]`` or ``[B, heads, Tq, Tk]``, where
    an axis may be 1. The kernel is the one that ``strict_environment`` allows.

    Not checked: whether Q and K are normalized, whether K and V are swapped, and whether the mask
    is a 0/1 mask in a floating-point dtype. Rows 12 to 16 compare their calls with the pinned
    module.
    """
    for name, x in (("q", q), ("k", k), ("v", v)):
        _require_projected(x, name, heads)
        _require(
            _same_kind(x, q),
            f"{name} must have the dtype and device of q, {q.dtype} on {q.device}, "
            f"got {x.dtype} on {x.device}",
        )
    _require(
        k.shape == v.shape,
        f"k and v must have one shape, got {tuple(k.shape)} and {tuple(v.shape)}",
    )
    _require(q.shape[0] == k.shape[0], f"q has {q.shape[0]} samples, but k has {k.shape[0]}")
    if mask is not None:
        _require_tensor(mask, "mask")
        _require(
            _same_kind(mask, q),
            f"mask must have the dtype and device of q, {q.dtype} on {q.device}, "
            f"got {mask.dtype} on {mask.device}",
        )
        shape = tuple(mask.shape)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        scores = (q.shape[0], heads.heads, q.shape[1], k.shape[1])
        _require(
            mask.ndim == 4 and all(size in (1, full) for size, full in zip(mask.shape, scores)),
            f"mask must broadcast to [B, heads, Tq, Tk] = {scores}, got {shape}",
        )

    batch = q.shape[0]
    q, k, v = (x.view(batch, -1, heads.heads, heads.dim_head).transpose(1, 2) for x in (q, k, v))
    attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attended.transpose(1, 2).reshape(batch, -1, heads.width)


def head_gate(attended: torch.Tensor, gate_logits: torch.Tensor, heads: HeadLayout) -> torch.Tensor:
    """Scale each head of each token by ``2 * sigmoid(logit)``.

    Not checked: whether ``gate_logits`` are logits rather than gates, which rows 12 to 16 must
    compare with the pinned module, and whether the call belongs to the STG path, where V passes
    through without a gate. If all samples are perturbed, rows 12 and 13 skip the norms, the
    attention and the gate. In a mixed batch they run them for all samples and then replace the
    result of the perturbed ones with V.
    """
    _require_projected(attended, "attended", heads)
    _require_tensor(gate_logits, "gate_logits")
    batch, tokens, _ = attended.shape
    expected = (batch, tokens, heads.heads)
    _require(
        gate_logits.shape == expected and _same_kind(gate_logits, attended),
        f"gate_logits must be {attended.dtype} [B, T, heads] = {expected} on {attended.device}, "
        f"got {gate_logits.dtype} {tuple(gate_logits.shape)} on {gate_logits.device}",
    )
    split = attended.view(batch, tokens, heads.heads, heads.dim_head)
    gates = 2.0 * torch.sigmoid(gate_logits)
    return (split * gates.unsqueeze(-1)).view(batch, tokens, heads.width)
