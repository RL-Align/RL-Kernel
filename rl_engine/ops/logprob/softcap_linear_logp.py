# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit WS1 softcap LM-head dispatch: selected log-probabilities and sampling logits.

``softcap_linear_logp`` returns FP32 ``log softmax(T * tanh(z * m / T))[target]`` under the
``lm-head-softcap-logprob-bf16-target-excluded-v3`` contract without materializing logits.
Backends are named by the caller: ``"cuda"`` (SM90 only), ``"triton"`` or ``"reference"``
(PyTorch, any device). There is no automatic fallback.
"""

from __future__ import annotations

from typing import Literal

from torch import Tensor

from rl_engine.reference.logprob.softcap_linear_logp import softcap_transform

Backend = Literal["cuda", "triton", "reference"]


def softcap_linear_logp(
    hidden: Tensor,
    weight: Tensor,
    target_ids: Tensor,
    *,
    cap: float,
    multiplier: float,
    backend: Backend,
) -> Tensor:
    """Differentiable FP32 selected log-probabilities, shape ``target_ids.shape``."""
    if backend == "cuda":
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

        return CudaSoftcapLinearLogpOp()(hidden, weight, target_ids, cap=cap, multiplier=multiplier)
    if backend == "triton":
        from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
            triton_softcap_linear_logp,
        )

        return triton_softcap_linear_logp(
            hidden, weight, target_ids, cap=cap, multiplier=multiplier
        )
    if backend == "reference":
        from rl_engine.reference.logprob import softcap_linear_logp as reference

        return reference.softcap_linear_logp(
            hidden, weight, target_ids, cap=cap, multiplier=multiplier
        )
    raise ValueError(f"unknown softcap_linear_logp backend {backend!r}")


def softcap_logits(projection: Tensor, *, cap: float, multiplier: float) -> Tensor:
    """FP32 view of the BF16 eager logit chain ``T * tanh(z * m / T)`` for sampling only."""
    return softcap_transform(projection, cap, multiplier).float()


__all__ = ["Backend", "softcap_linear_logp", "softcap_logits"]
