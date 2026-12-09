# SPDX-License-Identifier: Apache-2.0
"""Official-verl Plugin entry point for the DeepSeek-V4 ROCm training engine.

Import this module through actor_rollout_ref.model.external_lib. It registers
an EngineRegistry backend and keeps the DSV4-specific Megatron integration in
RL-Kernel rather than in a verl fork.
"""

import hashlib
import json
import os
from dataclasses import dataclass

# Ray/vLLM may expose the selected ROCm devices through HIP_VISIBLE_DEVICES.
# Keep the compatibility alias consistent before importing Megatron/verl.
if "CUDA_VISIBLE_DEVICES" not in os.environ and "HIP_VISIBLE_DEVICES" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"]

import torch
import torch.distributed as dist

from verl.utils import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry

from rl_engine.integrations.orchestrators.verl.native_engine import (
    RLKNativeMcoreEngineConfig,
    RLKNativeMegatronEngine,
)
from rl_engine.integrations.orchestrators.verl.dsv4_plugin_contract import (
    METADATA_KEY,
    build_weight_sync_metadata,
    encode_weight_sync_metadata,
)


def bind_actor_operators(model, *, sparse_workspace_bytes: int = 1 << 30) -> None:
    """Bind the production ROCm DSV4 operators used by the native Actor."""
    from rl_engine.integrations.engines.train.megatron.native_combine import bind_native_combine
    from rl_engine.integrations.engines.train.megatron.native_compressor import (
        bind_native_compressor,
    )
    from rl_engine.integrations.engines.train.megatron.native_compressor_projection import (
        bind_compressor_projection,
        bind_indexer_weights_proj,
    )
    from rl_engine.integrations.engines.train.megatron.native_hash_route import (
        bind_native_hash_route,
    )
    from rl_engine.integrations.engines.train.megatron.native_inverse_rope import (
        bind_native_inverse_rope,
    )
    from rl_engine.integrations.engines.train.megatron.native_indexer import (
        bind_production_indexer,
    )
    from rl_engine.integrations.engines.train.megatron.native_learned_route import (
        bind_native_learned_route,
    )
    from rl_engine.integrations.engines.train.megatron.native_router_projection import (
        bind_native_router_projection,
    )
    from rl_engine.integrations.engines.train.megatron.native_sparse import bind_native_sparse
    from rl_engine.integrations.engines.train.megatron.native_w4a16 import bind_native_w4a16

    for layer in model.decoder.layers[::2]:
        attention = layer.inner_layer.self_attention
        bind_native_sparse(
            attention.core_attention,
            max_workspace_bytes=sparse_workspace_bytes,
        )
        bind_native_inverse_rope(attention)
        if getattr(attention.core_attention, "compressor", None) is not None:
            bind_compressor_projection(attention.core_attention.compressor)
            bind_native_compressor(
                attention.core_attention.compressor,
                attention._rlk_qkv_preprocess,
            )
        if getattr(attention.core_attention, "indexer", None) is not None:
            bind_compressor_projection(attention.core_attention.indexer.compressor)
            bind_indexer_weights_proj(attention.core_attention.indexer)
            bind_production_indexer(
                attention.core_attention,
                attention._rlk_qkv_preprocess,
            )

    for layer in model.decoder.layers[1::2]:
        mlp = layer.inner_layer.mlp
        bind_native_router_projection(mlp.router)
        route_binder = bind_native_hash_route if mlp.router.is_hash_layer else bind_native_learned_route
        route_binder(mlp.router)
        bind_native_w4a16(mlp)
        bind_native_combine(mlp)


def logical_cases(input_ids):
    """Build stable logical keys from the actual unpadded token rows."""
    rows = list(input_ids.unbind())
    if not rows:
        raise ValueError("nonempty microbatch required")
    cases = {}
    for row in rows:
        tokens = row.detach().cpu().tolist()
        if not tokens or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("nonempty unpadded integer token sequences are required")
        identity = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        cases[identity] = {
            "id": identity,
            "prompt_token_ids": tokens,
            "response_token_ids": [],
        }
    return list(cases.values())


def _local_trainable_export_keys(model) -> set[str]:
    export_map = getattr(model, "_rlk_checkpoint_export_parameters", None)
    if not isinstance(export_map, dict):
        raise RuntimeError("native DSV4 checkpoint export map is missing")

    covered_parameter_ids = set()
    trainable_keys = set()
    for name, parameters in export_map.items():
        if isinstance(parameters, torch.nn.Parameter):
            parameters = (parameters,)
        else:
            parameters = tuple(parameters)
        trainable = [parameter for parameter in parameters if parameter.requires_grad]
        if trainable:
            trainable_keys.add(name)
            covered_parameter_ids.update(id(parameter) for parameter in trainable)

    missing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and id(parameter) not in covered_parameter_ids
    ]
    if missing:
        raise RuntimeError(
            "trainable DSV4 parameters are not covered by the native checkpoint export: "
            + ", ".join(missing[:20])
        )
    return trainable_keys


def _distributed_trainable_export_keys(model) -> set[str]:
    local_keys = sorted(_local_trainable_export_keys(model))
    if not (dist.is_available() and dist.is_initialized()):
        result = set(local_keys)
    else:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_keys)
        result = set().union(*(set(keys) for keys in gathered))
    if not result:
        raise RuntimeError("DSV4 Plugin found no trainable native checkpoint parameters")
    return result


@dataclass
class RLKVerlMcoreEngineConfig(RLKNativeMcoreEngineConfig):
    """Megatron Engine config selected through official verl EngineRegistry."""

    strategy: str = "rlk_verl_megatron"
    rlk_mhc_backend: str = "rocm_triton"
    rlk_allow_right_padding: bool = True
    rlk_sparse_workspace_bytes: int = 1 << 30

    def __post_init__(self):
        if self.strategy != "rlk_verl_megatron":
            raise ValueError("expected the explicit rlk_verl_megatron registration")
        object.__setattr__(self, "strategy", "rlk_megatron")
        try:
            super().__post_init__()
        finally:
            object.__setattr__(self, "strategy", "rlk_verl_megatron")


@EngineRegistry.register("language_model", "rlk_verl_megatron")
class RLKVerlMegatronEngine(RLKNativeMegatronEngine):
    """ROCm DSV4 Engine registered through verl's public EngineRegistry."""

    def initialize(self):
        super().initialize()
        for model in self._rlk_models:
            bind_actor_operators(
                model,
                sparse_workspace_bytes=self.engine_config.rlk_sparse_workspace_bytes,
            )
        self._rlk_trainable_export_keys = _distributed_trainable_export_keys(
            self._rlk_models[0]
        )

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        batch = next(batch_iter)
        self.rlk_logical_cases = logical_cases(batch["input_ids"])
        forced = tu.get_non_tensor_data(batch, key="forced_max_seqlen", default=0) or 0
        actual_max = max(len(row) for row in batch["input_ids"].unbind())
        tu.assign_non_tensor(
            batch,
            forced_max_seqlen=max(
                int(forced),
                actual_max,
                int(getattr(self.tf_config, "csa_window_size", 1)),
            ),
        )
        return super().forward_step(
            iter((batch,)),
            model,
            logits_processor_func,
            postprocess_micro_batch_func,
        )

    def _lm_head_logits_processor(self, logits, label, temperature, **kwargs):
        if not torch.all((temperature == 1) | (temperature == 0)):
            raise ValueError("RLK verl raw-score ABI requires temperature=1")
        unsupported = (
            "distillation_use_topk",
            "distillation_only",
            "score_centering",
            "calculate_sum_pi_squared",
        )
        if any(kwargs.get(key, False) for key in unsupported):
            raise ValueError("unsupported transformed policy score in RLK verl Engine")
        result = super()._lm_head_logits_processor(logits, label, temperature, **kwargs)
        result["log_probs"] = result["raw_log_probs"]
        return result

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        """Export trainable native tensors through verl's standard IPC sender.

        The quantized FP4/FP8 base weights remain checkpoint-loaded and frozen.
        The metadata sentinel is consumed by the RLK vLLM Worker Extension and
        is never passed to the vLLM model loader.
        """
        parameter_stream, peft_config = super().get_per_tensor_param(
            base_sync_done=base_sync_done,
            **kwargs,
        )
        if peft_config is not None:
            raise RuntimeError("DSV4 ROCm Plugin uses native trainable tensors, not PEFT adapters")

        exported = {}
        for name, value in parameter_stream:
            if name not in self._rlk_trainable_export_keys:
                continue
            if callable(value):
                value = value()
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name}: native checkpoint export did not return a tensor")
            exported[name] = value.detach()

        missing = self._rlk_trainable_export_keys - set(exported)
        if missing:
            raise RuntimeError(
                "standard IPC export is missing trainable DSV4 tensors: "
                + ", ".join(sorted(missing)[:20])
            )

        metadata = build_weight_sync_metadata(self.rlk_weight_version, exported)
        if dist.is_available() and dist.is_initialized():
            manifests = [None] * dist.get_world_size()
            dist.all_gather_object(manifests, metadata)
            if any(manifest != metadata for manifest in manifests):
                raise RuntimeError(
                    "DSV4 trainable export differs across Megatron ranks; "
                    "the current Plugin contract requires replicated trainable state"
                )

        first_tensor = next(iter(exported.values()))
        metadata_tensor = encode_weight_sync_metadata(metadata, first_tensor.device)

        def weight_stream():
            yield METADATA_KEY, metadata_tensor
            for name in sorted(exported):
                yield name, exported[name]

        return weight_stream(), None
