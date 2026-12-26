# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 self-attention with STG value-passthrough, and the gated residual (RFC #1208 row 12).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``Attention`` in ``ltx_core/model/transformer/attention.py``, which ``SelfAttention`` calls without
a context, and the residuals of ``ltx_core/model/transformer/transformer.py``. The tensor operations
keep the reference's order and dtypes, because both change bits. That is its pipeline path, without
autocast.

Each operation has a WS1 tier on the inputs that it receives
(``docs/contracts/ws1-numerical-precision-standard.md``): a linear is a *reduction*, and
``gated_residual`` is *elementwise*, where the gradient of a samplewise gate is a *reduction* over
its tokens. ``attention.py`` and ``rope.py`` name theirs.

No tier is defined for the whole module in BF16, where the roundings of all steps add up. Its
gradients can miss the *attention* tier, also if Q and K are independent, and no class of inputs is
known to be safe. ``to_q.weight`` and ``to_k.weight`` miss most: in a sweep of 216 runs with random
inputs at 672 and 6,144 tokens they were above the limit in 216 and 215, by up to 61.8 and 56.1
times. Those two maxima are at 6,144 tokens that share a vector, with Q, K and V biases of standard
deviation 1. The hidden-state gradient reached 0.94 times the limit in this sweep, and 1.17 in one
of 24 other runs at 672 tokens. (RTX PRO 6000 Blackwell, driver 580.105.08, torch 2.13.0.) The tests
name the inputs for which they hold a tier.
"""

from __future__ import annotations

import torch

from rl_engine.models.ltx.attention import (
    HeadLayout,
    _require,
    _require_projected,
    _require_tensor,
    _same_kind,
    head_attention,
    head_gate,
    projected_rms_norm,
)
from rl_engine.models.ltx.rope import RotaryTable, apply_rotary


class HeadAttention(torch.nn.Module):
    """The layers of one attention site, with the parameter names of the checkpoint.

    Q comes from a hidden state, K and V from a context. Their widths need not be ``heads.width``.
    Strict loading finds a wrong width.

    ``eps`` and ``gated`` are ``norm_eps`` and ``apply_gated_attention`` of the checkpoint header.
    They have no default, so that a missing header value cannot turn into one. Strict loading finds
    a wrong ``gated``. Nothing here finds a wrong ``eps``: row 20 compares the header.
    """

    def __init__(
        self, heads: HeadLayout, *, query_width: int, context_width: int, eps: float, gated: bool
    ) -> None:
        super().__init__()
        _require(isinstance(gated, bool), f"gated must be a bool, got {gated!r}")
        # Checked here too, because an all-perturbed call never reaches the norm.
        _require(
            isinstance(eps, float) and 0 < eps < 1,
            f"eps must be a float between 0 and 1, got {eps!r}",
        )
        width = heads.width
        self.heads = heads
        self.query_width = query_width
        self.context_width = context_width
        self.eps = eps
        self.q_norm = torch.nn.RMSNorm(width, eps=eps)
        self.k_norm = torch.nn.RMSNorm(width, eps=eps)
        self.to_q = torch.nn.Linear(query_width, width)
        self.to_k = torch.nn.Linear(context_width, width)
        self.to_v = torch.nn.Linear(context_width, width)
        self.to_gate_logits = torch.nn.Linear(query_width, heads.heads) if gated else None
        self.to_out = torch.nn.Sequential(torch.nn.Linear(width, query_width), torch.nn.Identity())

    def _attend(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        v: torch.Tensor,
        query_table: RotaryTable,
        context_table: RotaryTable,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the gated attention output before ``to_out``. ``v`` is ``to_v(context)``."""
        q = projected_rms_norm(self.to_q(hidden), self.q_norm.weight, self.heads, eps=self.eps)
        k = projected_rms_norm(self.to_k(context), self.k_norm.weight, self.heads, eps=self.eps)
        q = apply_rotary(q, query_table, self.heads)
        k = apply_rotary(k, context_table, self.heads)
        out = head_attention(q, k, v, self.heads, mask)
        if self.to_gate_logits is not None:
            out = head_gate(out, self.to_gate_logits(hidden), self.heads)
        return out


def _any_and_all_kept(keep: torch.Tensor | None, batch: int) -> tuple[bool, bool]:
    """Check a CPU ``[B]`` row of ``GuidancePlan.keep_mask``. ``None`` keeps every sample."""
    if keep is None:
        return True, True
    _require_tensor(keep, "keep")
    _require(
        keep.device.type == "cpu" and keep.shape == (batch,),
        f"keep must be a CPU [B] = [{batch}] tensor, got {tuple(keep.shape)} on {keep.device}",
    )
    _require(bool(((keep == 0) | (keep == 1)).all()), f"keep must hold only 0 and 1, got {keep}")
    return bool(keep.any()), bool(keep.all())


class SelfAttention(HeadAttention):
    """Self-attention of one stream: Q, K and V come from one state, as wide as all heads."""

    def __init__(self, heads: HeadLayout, *, eps: float, gated: bool) -> None:
        width = heads.width
        super().__init__(heads, query_width=width, context_width=width, eps=eps, gated=gated)

    def forward(
        self,
        hidden: torch.Tensor,
        table: RotaryTable,
        *,
        mask: torch.Tensor | None = None,
        keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the ``[B, T, width]`` update of the normalized, modulated state, before its gate.

        ``mask`` is added to the attention scores, as in ``head_attention``. ``keep`` is the CPU
        ``[B]`` row of ``GuidancePlan.keep_mask`` for this block and stream. A sample with 0 is
        perturbed: its ungated V replaces the attention output, and still goes through ``to_out``.
        If all are 0, only V is computed; ``table`` and ``mask`` are then not looked at, and the
        parameters of Q, K, norms and gate get no gradient. The tests hold a perturbed sample to the
        same output bits in both forms, at one batch size and with finite attention: only the mixed
        form spreads NaN or Inf from there.

        ``hidden`` should be contiguous, which row 18 must ensure. A transposed one is accepted and
        gives other bits, in the reference too.

        Not checked: whether ``hidden`` is normalized and modulated, and whether ``keep`` is the row
        of this block and stream. Row 18 binds both.
        """
        _require_projected(hidden, "hidden", self.heads)
        any_kept, all_kept = _any_and_all_kept(keep, hidden.shape[0])

        v = self.to_v(hidden)
        if not any_kept:
            return self.to_out(v)
        out = self._attend(hidden, hidden, v, table, table, mask)
        if keep is not None and not all_kept:
            kept = keep.to(out.device, out.dtype).view(-1, 1, 1)
            out = out * kept + v * (1 - kept)
        return self.to_out(out)


def gated_residual(
    state: torch.Tensor, update: torch.Tensor, gate: torch.Tensor, *, samplewise: bool = False
) -> torch.Tensor:
    """Return ``state + update * gate`` as a new tensor. ``state`` is never changed in place.

    All three are ``[B, T, width]``. With ``samplewise``, the gate has one value for all tokens of a
    sample instead: ``[B, 1, width]``, or ``[B, 1, 1]`` for a mask. NaN and Inf propagate.

    Not checked: whether ``gate`` is the gate of this stream and sublayer, and not its shift or
    scale. Rows 10, 16 and 18 own that.
    """
    for name, x in (("state", state), ("update", update), ("gate", gate)):
        _require_tensor(x, name)
        _require(
            _same_kind(x, state),
            f"{name} must have the dtype and device of state, {state.dtype} on {state.device}, "
            f"got {x.dtype} on {x.device}",
        )
    _require(
        state.ndim == 3 and state.numel() > 0 and state.is_floating_point(),
        f"state must be a floating-point [B, T, width] tensor, "
        f"got {state.dtype} {tuple(state.shape)}",
    )
    batch, _, width = state.shape
    _require(
        update.shape == state.shape,
        f"update must have the shape of state, {tuple(state.shape)}, got {tuple(update.shape)}",
    )
    shapes = ((batch, 1, width), (batch, 1, 1)) if samplewise else (tuple(state.shape),)
    _require(
        tuple(gate.shape) in shapes,
        f"gate must have one of the shapes {shapes} with samplewise={samplewise}, "
        f"got {tuple(gate.shape)}",
    )
    return state + update * gate
