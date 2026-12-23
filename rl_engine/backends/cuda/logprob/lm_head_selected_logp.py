# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Untied LM head with a fused selected raw logprob and an explicit recompute flag.

RFC #954 row 24. This is the strict train/rollout boundary for the raw model logp of the
selected token, ``log_softmax(hidden @ W^T)[target]`` with no temperature and no top-p
processing (section 4 item 14: the behavior logp is a separate field). It wraps
``sm90_deterministic_linear_logp``, whose vocabulary reduction is a frozen FP32
contract: BN-wide vocabulary tiles, a split count that is a function of the vocabulary
size only, ascending sequential cross-tile merges and IEEE ``expf`` / ``logf``.

The backward is its own autograd function: the logits are recomputed row by row with the
same strict kernel, ``dlogits`` is formed element-wise in FP32 and rounded once to BF16,
and ``dX`` / ``dW`` are two strict ``det_gemm`` products over the whole vocabulary. Every
step before the GEMMs is row-local and the GEMM tree is independent of the row count, so
``dX`` rows do not depend on the batch. (The generic ``sm90_deterministic_linear_logp``
backward uses FP32 cuBLAS and is left unchanged for the existing models.)

``independent_recompute`` is required and has no default. A trainer must pass ``True``
when it scores the tokens again from its own hidden states and weights, and the
evidence comparison below refuses a trainer result without it, so copied rollout
logprobs cannot be reported as a consistency test (section 4 item 1).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.cuda.logprob.linear_logp import (
    SM90_LINEAR_LOGP_CONTRACT_VERSION,
    SM90_N_SPLIT_CONTRACT,
    sm90_deterministic_linear_logp,
)
from rl_engine.backends.extension import _C

LM_HEAD_SELECTED_LOGP_BACKEND_ID = "rlkernel.lm_head_selected_logp.sm90.v1"
# Rows whose logits are recomputed at once in the backward. Every step on them is
# row-local, so the chunk size never changes a bit.
_BACKWARD_ROW_CHUNK = 512


class _SelectedLogpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, real_vocab_size):
        hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()
        # The backward GEMMs need a contiguous weight; callers may pass a view.
        weight = weight.contiguous()
        target_1d = target.reshape(-1).to(device=hidden.device, dtype=torch.long).contiguous()
        with torch.no_grad():
            logp, lse = sm90_deterministic_linear_logp(
                hidden_2d, weight, target_1d, real_vocab_size=real_vocab_size
            )
        ctx.save_for_backward(hidden_2d, weight, target_1d, lse)
        ctx.real_vocab_size = real_vocab_size
        ctx.lead_shape = hidden.shape[:-1]
        return logp.reshape(ctx.lead_shape), lse.reshape(ctx.lead_shape)

    @staticmethod
    def backward(ctx, grad_logp, grad_lse):
        hidden, weight, target, lse = ctx.saved_tensors
        if grad_logp is None and grad_lse is None:
            return None, None, None, None
        rows = hidden.size(0)
        zeros = torch.zeros_like(lse)
        g_logp = zeros if grad_logp is None else grad_logp.reshape(-1).float()
        g_lse = zeros if grad_lse is None else grad_lse.reshape(-1).float()
        dlogits = torch.empty((rows, weight.size(0)), dtype=torch.bfloat16, device=hidden.device)
        with torch.no_grad():
            for start in range(0, rows, _BACKWARD_ROW_CHUNK):
                stop = min(rows, start + _BACKWARD_ROW_CHUNK)
                _, _, logits = sm90_deterministic_linear_logp(
                    hidden[start:stop],
                    weight,
                    target[start:stop],
                    return_logits=True,
                    real_vocab_size=ctx.real_vocab_size,
                )
                chunk_lse = lse[start:stop].reshape(-1, 1)
                # d logp / d logits = onehot - softmax; d lse / d logits = softmax.
                grad = (
                    torch.exp(logits - chunk_lse)
                    * (g_lse[start:stop] - g_logp[start:stop])[:, None]
                )
                index = torch.arange(stop - start, device=hidden.device)
                grad[index, target[start:stop]] += g_logp[start:stop]
                dlogits[start:stop] = grad.to(torch.bfloat16)
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden = det_gemm_linear_input_gradient(
                dlogits, weight, native_op=_C.det_gemm_fwd
            ).reshape(*ctx.lead_shape, hidden.size(-1))
        if ctx.needs_input_grad[1]:
            grad_weight = det_gemm_linear_weight_gradient(
                hidden, dlogits, native_op=_C.det_gemm_db_transposed
            )
        return grad_hidden, grad_weight, None, None


@dataclass(frozen=True)
class SelectedLogp:
    """Raw selected-token logp (FP32) and the log-sum-exp it was normalized with."""

    logp: torch.Tensor
    lse: torch.Tensor
    independent_recompute: bool
    provenance: Mapping[str, Any]


def lm_head_selected_logp(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    independent_recompute: bool,
    real_vocab_size: int = -1,
) -> SelectedLogp:
    """Score ``target_ids`` under the untied LM head ``[vocab, hidden]``.

    ``real_vocab_size`` masks padded vocabulary rows (for example 248320 padded onto the
    tokenizer's real vocabulary) to ``-inf`` in the log-sum-exp on every rank; ``-1``
    scores the whole table. Gradients flow to ``hidden`` and ``lm_head_weight`` when they
    require them.
    """

    if not isinstance(independent_recompute, bool):
        raise TypeError("independent_recompute must be an explicit bool")
    if lm_head_weight.dim() != 2:
        raise ValueError("lm_head_weight must be [vocab, hidden]")
    if hidden.size(-1) != lm_head_weight.size(1):
        raise ValueError(
            f"hidden size {hidden.size(-1)} does not match lm_head_weight {lm_head_weight.size(1)}"
        )
    if hidden.dtype != torch.bfloat16 or lm_head_weight.dtype != torch.bfloat16:
        raise TypeError("lm_head_selected_logp is BF16 only")
    needs_grad = torch.is_grad_enabled() and (hidden.requires_grad or lm_head_weight.requires_grad)
    if needs_grad:
        logp, lse = _SelectedLogpFunction.apply(
            hidden, lm_head_weight, target_ids, int(real_vocab_size)
        )
    else:
        logp, lse = sm90_deterministic_linear_logp(
            hidden,
            lm_head_weight,
            target_ids,
            real_vocab_size=int(real_vocab_size),
        )
    vocab = int(lm_head_weight.size(0))
    provenance = {
        "backend_id": LM_HEAD_SELECTED_LOGP_BACKEND_ID,
        "contract_version": SM90_LINEAR_LOGP_CONTRACT_VERSION,
        "vocab_split_count": SM90_N_SPLIT_CONTRACT,
        "logp_kind": "raw",
        "vocab_size": vocab,
        "real_vocab_size": vocab if int(real_vocab_size) < 0 else int(real_vocab_size),
        "hidden_size": int(lm_head_weight.size(1)),
        "tokens": int(logp.numel()),
        "independent_recompute": independent_recompute,
    }
    return SelectedLogp(logp, lse, independent_recompute, provenance)


def compare_selected_logp(trainer: SelectedLogp, rollout: SelectedLogp) -> dict[str, Any]:
    """Strict train/rollout comparison of two raw selected-logp results (section 4 item 7).

    Raises when the trainer result is not an independent recompute, when the two results
    share storage, when the scoring contracts differ, or when there are no valid tokens
    or any value is non-finite. Otherwise returns the mismatch statistics.
    """

    if not trainer.independent_recompute:
        raise ValueError(
            "the trainer logp is not marked independent_recompute=True; copied rollout "
            "logprobs are never a consistency test"
        )
    if trainer.logp.numel() == 0:
        raise ValueError("no valid tokens to compare")
    # the storage, not the tensor start: two offset views of one buffer are not independent
    if trainer.logp.untyped_storage().data_ptr() == rollout.logp.untyped_storage().data_ptr():
        raise ValueError("trainer and rollout logp share storage; not an independent recompute")
    for key in (
        "backend_id",
        "contract_version",
        "vocab_split_count",
        "logp_kind",
        "vocab_size",
        "real_vocab_size",
        "hidden_size",
    ):
        if key not in trainer.provenance or key not in rollout.provenance:
            raise ValueError(f"trainer and rollout provenance must both record {key}")
        if trainer.provenance[key] != rollout.provenance[key]:
            raise ValueError(f"trainer and rollout disagree on {key}")
    if trainer.logp.shape != rollout.logp.shape:
        raise ValueError(
            f"shape mismatch: trainer {tuple(trainer.logp.shape)} vs rollout "
            f"{tuple(rollout.logp.shape)}"
        )
    tokens = int(trainer.logp.numel())
    if not (bool(torch.isfinite(trainer.logp).all()) and bool(torch.isfinite(rollout.logp).all())):
        raise ValueError("non-finite selected logp")
    trainer_bits = trainer.logp.contiguous().view(torch.int32)
    rollout_bits = rollout.logp.contiguous().view(torch.int32)
    mismatched = int((trainer_bits != rollout_bits).sum().item())
    diff = (trainer.logp.double() - rollout.logp.double()).abs()
    return {
        "tokens": tokens,
        "mismatched": mismatched,
        "mean_abs_diff": float(diff.mean().item()),
        "max_abs_diff": float(diff.max().item()),
        "backend_id": trainer.provenance["backend_id"],
        "contract_version": trainer.provenance["contract_version"],
    }


__all__ = [
    "LM_HEAD_SELECTED_LOGP_BACKEND_ID",
    "SelectedLogp",
    "compare_selected_logp",
    "lm_head_selected_logp",
]
