# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Megatron-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Optional

import torch

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.engines.train.offload import (
    DeviceSpec,
    EngineShardingStrategy,
    OffloadConfigError,
    OffloadScope,
    OffloadStateError,
    ShardingOffloadConfig,
    TrainStateOffloadController,
)
from rl_engine.runtime.plan import IntegrationPlan


class MegatronIntegration(FrameworkOperatorIntegration):
    def __init__(
        self,
        plan: IntegrationPlan,
        *,
        rl_kernel_operators: Mapping[str, Callable[..., Any]],
        offload_controller: Optional[TrainStateOffloadController] = None,
    ) -> None:
        super().__init__(
            framework="megatron",
            target="training",
            plan=plan,
            rl_kernel_operators=rl_kernel_operators,
        )
        self.offload_controller = offload_controller

    def attach_offload_controller(
        self,
        controller: TrainStateOffloadController,
    ) -> TrainStateOffloadController:
        if not isinstance(controller, TrainStateOffloadController):
            raise TypeError(
                "controller must be a TrainStateOffloadController, "
                f"got {type(controller).__name__}"
            )
        self.offload_controller = controller
        return controller

    @staticmethod
    def packed_forward(
        model,
        tokens,
        attention_mask,
        position_ids,
        response_mask,
        loss_mask,
        *,
        cp_world_size=1,
        packed_seq_params=None,
    ):
        """Explicit dense Qwen input boundary for recomputation and training.

        Return packed model output, mapping and selectors. The caller can drop the
        batch after loss construction. Autograd retains only its live dependencies.
        No mapping or model activation is cached across rollout or optimizer steps.
        """
        from rl_engine.runtime.registry import kernel_registry

        if packed_seq_params is not None or cp_world_size != 1:
            raise ValueError("expected unpacked inputs and CP=1")
        pack = kernel_registry.get_op("training_pack", tokens.device)
        batch = pack(tokens, attention_mask, position_ids, response_mask, loss_mask)
        if not batch.tokens.numel():
            return None, batch.layout, batch.response_mask, batch.loss_mask
        from megatron.core.packed_seq_params import PackedSeqParams

        params = PackedSeqParams(**batch.layout.thd_kwargs())
        output = model(
            input_ids=batch.tokens.unsqueeze(0),
            position_ids=batch.position_ids.unsqueeze(0),
            attention_mask=None,
            packed_seq_params=params,
        )
        return output, batch.layout, batch.response_mask, batch.loss_mask

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


def _require_pos_int(raw: Any, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise OffloadConfigError(f"{name} must be a positive int, got {raw!r}")
    return raw


def sharding_offload_config_from_megatron(
    megatron_config: Any,
    *,
    scope: OffloadScope = OffloadScope.OPTIMIZER_ONLY,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cpu",
    pin_memory: bool = False,
    verify_checksum_on_restore: bool = False,
) -> ShardingOffloadConfig:
    """Derive a validated ShardingOffloadConfig from a duck-typed Megatron config."""
    use_dist_opt = getattr(megatron_config, "use_distributed_optimizer", True)
    if not isinstance(use_dist_opt, bool):
        raise OffloadConfigError(
            "megatron_config.use_distributed_optimizer must be a bool, "
            f"got {type(use_dist_opt).__name__}"
        )
    ws = _require_pos_int(world_size, "world_size")
    tp_size = _require_pos_int(
        getattr(megatron_config, "tensor_model_parallel_size", 1), "tensor_model_parallel_size"
    )
    pp_size = _require_pos_int(
        getattr(megatron_config, "pipeline_model_parallel_size", 1), "pipeline_model_parallel_size"
    )
    cp_size = _require_pos_int(
        getattr(megatron_config, "context_parallel_size", 1), "context_parallel_size"
    )
    model_parallel = tp_size * pp_size * cp_size
    dp_size = getattr(megatron_config, "data_parallel_size", None)
    if dp_size is None:
        if ws % model_parallel != 0:
            raise OffloadConfigError(
                "world_size must be divisible by tp*pp*cp when data_parallel_size is omitted "
                f"(world_size={ws}, tp={tp_size}, pp={pp_size}, cp={cp_size})"
            )
        dp_size = ws // model_parallel
    else:
        dp_size = _require_pos_int(dp_size, "data_parallel_size")
        if dp_size * model_parallel > ws or ws % (dp_size * model_parallel) != 0:
            raise OffloadConfigError(
                "dp*tp*pp*cp must divide world_size "
                f"(dp={dp_size}, tp={tp_size}, pp={pp_size}, cp={cp_size}, world_size={ws})"
            )
    strategy = (
        EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER
        if use_dist_opt
        else EngineShardingStrategy.NONE
    )
    return ShardingOffloadConfig(
        strategy=strategy,
        scope=scope,
        rank=rank,
        world_size=world_size,
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        device=device,
        pin_memory=pin_memory,
        verify_checksum_on_restore=verify_checksum_on_restore,
    )


def create_megatron_offload_controller(
    model: torch.nn.Module,
    *,
    megatron_config: Any = None,
    config: Optional[ShardingOffloadConfig] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scope: OffloadScope = OffloadScope.OPTIMIZER_ONLY,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cpu",
    pin_memory: bool = False,
    verify_checksum_on_restore: bool = False,
    **controller_kwargs: Any,
) -> TrainStateOffloadController:
    """Create a Megatron-wired offload controller without importing megatron-core."""
    resolved_config = (
        config
        if config is not None
        else sharding_offload_config_from_megatron(
            megatron_config,
            scope=scope,
            rank=rank,
            world_size=world_size,
            device=device,
            pin_memory=pin_memory,
            verify_checksum_on_restore=verify_checksum_on_restore,
        )
    )
    def _wire(
        off_key: str, res_key: str, owners: tuple[Any, ...], pairs: tuple[tuple[str, str], ...]
    ) -> None:
        if controller_kwargs.get(off_key) is not None or controller_kwargs.get(res_key) is not None:
            return
        for owner in owners:
            for oa, ra in pairs:
                ofn, rfn = getattr(owner, oa, None), getattr(owner, ra, None)
                if callable(ofn) and callable(rfn):
                    expected_dev = resolved_config.device_spec

                    def _restore_wired(
                        _x: Any,
                        dest: DeviceSpec,
                        _f: Callable[[], None] = rfn,
                        _expected: DeviceSpec = expected_dev,
                        _method: str = ra,
                    ) -> None:
                        if dest != _expected:
                            raise OffloadStateError(
                                f"Megatron native {_method}() only restores to configured device "
                                f"{_expected}, cannot restore to {dest}"
                            )
                        _f()

                    controller_kwargs[off_key] = lambda _x, _f=ofn: _f()
                    controller_kwargs[res_key] = _restore_wired
                    return

    _wire(
        "engine_offload_optimizer_hook",
        "engine_restore_optimizer_hook",
        (optimizer,),
        (("offload_optimizer_states", "reload_optimizer_states"),),
    )
    _wire(
        "engine_offload_parameters_hook",
        "engine_restore_parameters_hook",
        (optimizer, model),
        (
            ("offload_model_params", "reload_model_params"),
            ("offload_parameters", "reload_parameters"),
        ),
    )
    return TrainStateOffloadController(
        model, resolved_config, optimizer=optimizer, **controller_kwargs
    )


__all__ = [
    "MegatronIntegration",
    "create_megatron_offload_controller",
    "sharding_offload_config_from_megatron",
]
