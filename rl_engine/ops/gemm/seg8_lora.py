# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in unmerged LoRA linear under contract ``seg8_lora_fp32_sm90.v1`` (SM90 only).

``y = W x + s * B (A x)`` with the LoRA term entering at the fold point of the base GEMM's FP32
canonical root (``docs/contracts/seg8-lora-fp32-sm90.md``). ``STRICT`` is the strict LoRA path the
rollout (prefill, chunked prefill, decode) and the trainer (forward + deterministic dX, dA, dB)
share:

* ``STRICT.prep(w, a, b, slices, backward=False)``: weight-derived operands and cached TMA maps;
* ``STRICT.forward(x, w, a, b, s, slices=, seg_k=, prep=)`` -> ``y``;
* ``STRICT.forward_backward(x, w, a, b, s, g, slices=, seg_k=, seg_n=, prep=)`` -> ``(y, dx, da, db)``.

``seg_k`` / ``seg_n`` are the canonical segments the reduced dimension of this call holds (8 at
TP1; 8 / tp on a row-parallel rank for the forward, on a column-parallel rank for dX: the
planes are then the rank's FP32 payload and the fold kernel stands in for the post-collective
step). Every call returns fresh outputs and is CUDA-graph capturable (no host synchronisation).
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators import seg8_lora as contract


def _be():
    from rl_engine.backends.cuda.gemm import seg8_lora as be

    return be


class Seg8LoraFoldPoint:
    """Fold-point strict LoRA: base seg8 launch (+ u / v as an extra N-tile) -> light fold kernel."""

    name = "seg8_lora foldpoint (base + u/v extra N-tile -> seg8_lora_fold_kernel; dA/dB seg8)"
    contract = contract.CONTRACT_VERSION

    def prep(self, w, a, b, slices, *, backward=False):
        return _be().lora_prep(w, a, b, slices, backward=backward)

    @staticmethod
    def _rows(x, k):
        x2 = x.reshape(-1, k)
        return x2 if x2.is_contiguous() else x2.contiguous()

    def forward(self, x, w, a, b, s, *, slices, seg_k, prep):
        x2 = self._rows(x, prep.k)
        y, _ = _be().lora_forward(x2, s, prep, segments=seg_k)
        return y.reshape(*x.shape[:-1], prep.n)

    def forward_backward(self, x, w, a, b, s, g, *, slices, seg_k, seg_n, prep):
        if not prep.backward:
            raise ValueError(f"{contract.CONTRACT_VERSION}: prep(..., backward=True) is required")
        be = _be()
        x2 = self._rows(x, prep.k)
        g2 = self._rows(g, prep.n)
        y, u = be.lora_forward(x2, s, prep, segments=seg_k, write_u=True)
        dx, v = be.lora_dx(g2, s, prep, segments=seg_n)
        da, db = be.lora_grads(x2, g2, u, v, s, prep)
        return y, dx, da, db


STRICT = Seg8LoraFoldPoint()


def seg8_lora_linear(x: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor,
                     lora_b: torch.Tensor, scaling: float, *, slices: int = 1, prep=None):
    """TP1 ``x @ W.T + s * (x @ A.T) @ B.T`` (BF16 out) under ``seg8_lora_fp32_sm90.v1``."""

    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, lora_a, lora_b)):
        raise NotImplementedError(
            f"{contract.CONTRACT_VERSION}: use STRICT.forward_backward for the training step"
        )
    if prep is None:
        prep = STRICT.prep(weight, lora_a, lora_b, slices)
    return STRICT.forward(x, weight, lora_a, lora_b, scaling, slices=slices, seg_k=8, prep=prep)


__all__ = ["STRICT", "Seg8LoraFoldPoint", "seg8_lora_linear"]
