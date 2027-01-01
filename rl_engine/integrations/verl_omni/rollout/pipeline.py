# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""verl-omni's MiniMax H3 FlowGRPO rollout pipeline, plus the per-step digests.

Importing this module (``actor_rollout_ref.rollout.external_lib``) registers the subclass in place
of the stock pipeline. The denoising loop is verl-omni's.
"""

from __future__ import annotations

from typing import Any

from verl_omni.pipelines.minimax_h3_flow_grpo.vllm_omni_rollout_adapter import (
    MiniMaxH3PipelineWithLogProb,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

from ..digests import DIGEST_FIELDS, record_sde_steps


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="flow_grpo")
class RLKernelH3PipelineWithLogProb(MiniMaxH3PipelineWithLogProb):
    """The stock pipeline with two more replay fields, ``rlk_h3_*_digest``."""

    def diffuse(self, *args: Any, **kwargs: Any):
        with record_sde_steps() as recorder:
            latents = super().diffuse(*args, **kwargs)
        self._flow_grpo_trajectory.update(recorder.fields())
        return latents

    def forward(self, request: Any):
        result = super().forward(request)
        digests = {field: self._flow_grpo_trajectory[field] for field in DIGEST_FIELDS}
        result.output["metadata"]["rl"].update(digests)
        return result
