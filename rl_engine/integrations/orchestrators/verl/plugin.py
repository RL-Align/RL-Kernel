# SPDX-License-Identifier: Apache-2.0
# isort: skip_file
# Copyright 2026 Individual Contributor
"""Import through model.external_lib to register the native DSV4 ROCm backend."""

import hashlib
import json
from dataclasses import dataclass

import torch

from .native_engine import RLKNativeMcoreEngineConfig, RLKNativeMegatronEngine

# native_engine installs the pinned process-local import adapters first.
from verl.workers.engine.base import EngineRegistry  # noqa: E402


def logical_cases(input_ids):
    """Unpadded token rows define identities; token zero remains a valid BOS."""
    cases = {}
    for row in input_ids.unbind():
        tokens = row.detach().cpu().tolist()
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("nonempty unpadded integer token rows required")
        identity = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        cases[identity] = dict(id=identity, prompt_token_ids=tokens, response_token_ids=[])
    if not cases:
        raise ValueError("empty microbatch")
    return list(cases.values())


@dataclass
class DSV4ROCmEngineConfig(RLKNativeMcoreEngineConfig):
    strategy: str = "rlk_dsv4_rocm"
    rlk_mhc_backend: str = "rocm_triton"
    rlk_allow_right_padding: bool = True
    rlk_sparse_workspace_bytes: int = 1 << 30

    def __post_init__(self):
        if self.strategy != "rlk_dsv4_rocm":
            raise ValueError("expected rlk_dsv4_rocm backend")
        object.__setattr__(self, "strategy", "rlk_megatron")
        try:
            super().__post_init__()
        finally:
            object.__setattr__(self, "strategy", "rlk_dsv4_rocm")
        if self.rlk_weight_version != 0:
            raise ValueError("plugin starts from the original checkpoint at version zero")
        if self.use_remove_padding or self.use_fused_kernels:
            raise ValueError("native original checkpoint requires ordinary BSHD execution")


def validate_trainable_export(model):
    """Every trainable Parameter must be represented by the original-name export."""
    names = [name for name, _ in model._rlk_checkpoint_export]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate original checkpoint export name")
    mapped = {
        id(p)
        for name, params in model._rlk_checkpoint_export_parameters.items()
        if name in names
        for p in params
    }
    missing = [
        name for name, p in model.named_parameters() if p.requires_grad and id(p) not in mapped
    ]
    if missing:
        raise RuntimeError(f"trainable parameters absent from weight export: {missing}")


def validate_optimizer_coverage(models, optimizer):
    """Include MCore's original low-precision groups alongside FP32 master groups."""
    registered = set()

    def visit(current):
        for group in current.param_groups:
            registered.update(id(p) for p in group["params"])
        for attr in ("float16_groups", "fp32_from_fp32_groups"):
            for group in getattr(current, attr, ()):
                registered.update(id(p) for p in group)
        for child in getattr(current, "chained_optimizers", ()):
            visit(child)

    visit(optimizer)
    missing = [
        name
        for model in models
        for name, p in model.named_parameters()
        if p.requires_grad and id(p) not in registered
    ]
    if missing:
        raise RuntimeError(f"trainable parameters absent from optimizer: {missing}")


@EngineRegistry.register("language_model", "rlk_dsv4_rocm", vendor="amd")
class DSV4ROCmEngine(RLKNativeMegatronEngine):
    """Native verl schedule and loss, with RLK operator and weight boundaries."""

    def initialize(self):
        from .actor_bindings import bind_actor_operators
        from .weight_protocol import checkpoint_identity

        super().initialize()
        self._rlk_checkpoint_identity = checkpoint_identity(self.model_config.local_path)
        for model in self._rlk_models:
            bind_actor_operators(
                model, sparse_workspace_bytes=self.engine_config.rlk_sparse_workspace_bytes
            )
            validate_trainable_export(model)

    def _build_optimizer(self):
        optimizer = super()._build_optimizer()
        validate_optimizer_coverage(self._rlk_models, optimizer)
        return optimizer

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        from verl.utils import tensordict_utils as tu

        batch = next(batch_iter)
        self.rlk_logical_cases = logical_cases(batch["input_ids"])
        forced = tu.get_non_tensor_data(batch, key="forced_max_seqlen", default=0) or 0
        actual = max(len(row) for row in batch["input_ids"].unbind())
        tu.assign_non_tensor(
            batch,
            forced_max_seqlen=max(
                int(forced), actual, int(getattr(self.tf_config, "csa_window_size", 1))
            ),
        )
        return super().forward_step(
            iter((batch,)), model, logits_processor_func, postprocess_micro_batch_func
        )

    def _lm_head_logits_processor(self, logits, label, temperature, **kwargs):
        if not torch.all((temperature == 1) | (temperature == 0)):
            raise ValueError("raw policy logprobs require temperature=1 (zero only for padding)")
        if any(
            kwargs.get(key, False)
            for key in (
                "distillation_use_topk",
                "distillation_only",
                "score_centering",
                "calculate_sum_pi_squared",
            )
        ):
            raise ValueError("transformed policy scores are unsupported")
        result = super()._lm_head_logits_processor(logits, label, temperature, **kwargs)
        result["log_probs"] = result["raw_log_probs"]
        return result

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        from megatron.core import parallel_state as mpu
        from rl_engine.integrations.engines.train.megatron.checkpoint import (
            export_native_checkpoint_parameters,
        )

        from .ownership import distributed_export
        from .weight_protocol import weight_stream

        # The official naive sync path calls export after automatic CPU offload.
        # Match its native exporter: NCCL broadcasts and HIP IPC need GPU storage.
        self.to("cuda", model=True, optimizer=False, grad=False)
        model = self._rlk_models[0]
        validate_trainable_export(model)
        state = {}
        for name, value in export_native_checkpoint_parameters(model):
            if name in state:
                raise ValueError(f"duplicate original export name: {name}")
            state[name] = value
        tensors, manifest = distributed_export(
            state,
            pp=mpu.get_pipeline_model_parallel_rank(),
            dp=mpu.get_data_parallel_rank(),
            ep=mpu.get_expert_model_parallel_rank(),
            expert_dp=mpu.get_expert_data_parallel_rank(),
            pp_size=mpu.get_pipeline_model_parallel_world_size(),
            dense_dp=mpu.get_data_parallel_world_size(),
            ep_size=mpu.get_expert_model_parallel_world_size(),
            version=self.rlk_weight_version,
        )
        return (
            weight_stream(
                tensors,
                manifest=manifest,
                version=self.rlk_weight_version,
                checkpoint=self._rlk_checkpoint_identity,
                device=next(iter(state.values())).device,
            ),
            None,
        )
