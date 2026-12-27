# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer LM head: selected-token log-probabilities and FP32 sampling logits.

``selected_logprob`` is the number trainer and rollout must agree on bit for bit. At TP1 it
is the WS1 ``softcap_linear_logp`` (``T * tanh(z * m / T)`` without materialized logits);
at TP > 1 it is ``vocab_parallel_softcap_logp`` over the deterministic TP collective.
``logits`` is for sampling only: the strict [G] projection followed by the BF16 eager softcap
chain, returned as FP32. A sampled token's reported log-probability must come from
``selected_logprob``, never from these logits.

With ``one_pass`` (SM100 builds, TP1) the logits come from the projection of ``selected_logprob``
itself: ``sample`` runs it once per step and ``sampled_logprob`` returns the bits
``selected_logprob`` gives for the sampled ids, without a second GEMM. The sampled distribution
is then the reported one; two projections of different reduction order can differ by a rounding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor

from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from rl_engine.ops.logprob.softcap_linear_logp import softcap_linear_logp, softcap_logits

if TYPE_CHECKING:
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import (
        SoftcapSample,
        SoftcapSampleBuffers,
    )
    from rl_engine.models.muse_glimmer.model import MuseWeights

__all__ = ["MuseHead"]


class MuseHead:
    """The LM head of one loaded model (local vocabulary shard at TP > 1)."""

    def __init__(self, weights: MuseWeights, *, backend: str, ops: frozenset[str] = frozenset()):
        self.weight = weights.lm_head
        self.config = weights.config
        self.tp = weights.tp
        self.backend = backend
        self.ops = ops  # gen-2 ops (``gen2.py``); ``seg8`` takes the sampling projection

    def selected_logprob(self, hidden: Tensor, target_ids: Tensor) -> Tensor:
        """FP32 ``log p(target)`` per row of final-normed BF16 ``hidden [T, H]``."""
        if self.tp.world == 1:
            return softcap_linear_logp(
                hidden,
                self.weight,
                target_ids,
                cap=self.config.softcap,
                multiplier=self.config.output_multiplier,
                backend=self.backend,  # type: ignore[arg-type]
            )
        from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import (
            vocab_parallel_softcap_logp,
        )

        return vocab_parallel_softcap_logp(
            hidden, self.weight, target_ids, collective=self.tp.collective, backend=self.backend
        )

    @property
    def one_pass(self) -> bool:
        """Whether a sampled step runs one projection (``sample`` / ``sampled_logprob``)."""
        if self.tp.world != 1 or self.backend != "cuda":
            return False
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import softcap_sample_active

        return softcap_sample_active()

    def sample(
        self, hidden: Tensor, *, buffers: SoftcapSampleBuffers | None = None
    ) -> SoftcapSample:
        """The step's projection: ``.logits`` to sample from, the rest for ``sampled_logprob``."""
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import softcap_sample

        return softcap_sample(
            hidden,
            self.weight,
            cap=self.config.softcap,
            multiplier=self.config.output_multiplier,
            buffers=buffers,
        )

    def sampled_logprob(self, sample: SoftcapSample, target_ids: Tensor, **flags: Any) -> Any:
        """``selected_logprob`` of the rows ``sample`` was made from, bit for bit. ``flags``
        (``flag``, ``flag_bit``): report bad ids on the device instead (``softcap_sampled_logp``).
        """
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import softcap_sampled_logp

        return softcap_sampled_logp(sample, target_ids, **flags)

    def logits(self, hidden: Tensor) -> Tensor:
        """FP32 soft-capped logits ``[T, vocab]`` for sampling (TP1)."""
        if self.tp.world != 1:
            raise NotImplementedError("sampling logits are gathered by the engine at TP > 1")
        if self.one_pass:
            return self.sample(hidden).logits
        if "seg8" in self.ops:
            from rl_engine.models.muse_glimmer.gen2 import seg8_dense_linear

            projection = seg8_dense_linear(hidden, self.weight)
        else:
            projection = fixed_leaf_linear(
                hidden, self.weight, backend=self.backend  # type: ignore[arg-type]
            )
        return softcap_logits(
            projection, cap=self.config.softcap, multiplier=self.config.output_multiplier
        )
