# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in native Wan adapters for the pinned VeRL-Omni external_lib setting."""

from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.wan22_dance_grpo.diffusers_training_adapter import Wan22DanceGRPO
from verl_omni.pipelines.wan22_dance_grpo.vllm_omni_rollout_adapter import (
    Wan22DanceGRPOPipelineWithLogProb,
    _unwrap_single_request,
)

from .sync import WanSync


@DiffusionModelBase.register("WanPipeline", algorithm="dance_grpo")
class WanTraining(Wan22DanceGRPO):
    """Keep the upstream native computation and verify live replicas before replay."""

    @classmethod
    def bind_sync(
        cls, module, *, bind, report, world_size, checkpoint, model_config, rollout_config
    ):
        if getattr(module, "_wan_sync", None) is not None:
            raise RuntimeError("already bound")
        if rollout_config.tensor_model_parallel_size != 1:
            raise ValueError("Wan sync requires tensor_model_parallel_size=1")
        if model_config.lora_rank and model_config.lora_dtype != "fp32":
            raise ValueError("Wan sync requires lora_dtype=fp32")
        bind()
        module._wan_sync = WanSync(report, world_size, checkpoint)
        return module._wan_sync

    @classmethod
    def prepare_model_inputs(cls, module, *args, **kwargs):
        module._wan_sync.before_replay()
        return super().prepare_model_inputs(module, *args, **kwargs)


@VllmOmniPipelineBase.register("WanPipeline", algorithm="dance_grpo")
class WanRollout(Wan22DanceGRPOPipelineWithLogProb):
    """The worker installs the guard on the live native pipeline before its first rollout."""

    def install_verifier(self, verify):
        if not callable(verify) or hasattr(self, "_wan_verify"):
            raise ValueError("expected one live Wan verifier")
        self._wan_verify = verify
        self._wan_failed = False

    def forward(self, req, *args, **kwargs):
        # The pinned engine sends this sentinel before the worker can bind.
        # The parent returns an empty output without touching the model.
        prompt = _unwrap_single_request(req).prompt
        if isinstance(prompt, dict) and prompt.get("prompt") == "dummy run":
            return super().forward(req, *args, **kwargs)
        if getattr(self, "_wan_failed", True):
            raise RuntimeError("no verified Wan binding")
        self._wan_failed = True
        self._wan_verify()
        self._wan_failed = False
        return super().forward(req, *args, **kwargs)
