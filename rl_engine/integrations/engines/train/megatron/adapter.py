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

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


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
    tp_size = getattr(megatron_config, "tensor_model_parallel_size", 1)
    dp_size = getattr(megatron_config, "data_parallel_size", None)
    if dp_size is None:
        if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size < 1:
            raise OffloadConfigError(
                f"tensor_model_parallel_size must be a positive int, got {tp_size!r}"
            )
        dp_size = max(1, world_size // tp_size) if world_size >= tp_size else 1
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
    if controller_kwargs.get("engine_offload_optimizer_hook") is None and optimizer is not None:
        native_offload = getattr(optimizer, "offload_optimizer_states", None)
        if callable(native_offload):

            def _megatron_offload_opt(_opt: torch.optim.Optimizer) -> None:
                native_offload()

            controller_kwargs["engine_offload_optimizer_hook"] = _megatron_offload_opt
    if controller_kwargs.get("engine_restore_optimizer_hook") is None and optimizer is not None:
        native_reload = getattr(optimizer, "reload_optimizer_states", None)
        if callable(native_reload):

            def _megatron_reload_opt(_opt: torch.optim.Optimizer, _dev: DeviceSpec) -> None:
                native_reload()

            controller_kwargs["engine_restore_optimizer_hook"] = _megatron_reload_opt
    return TrainStateOffloadController(
        model, resolved_config, optimizer=optimizer, **controller_kwargs
    )


__all__ = [
    "MegatronIntegration",
    "create_megatron_offload_controller",
    "sharding_offload_config_from_megatron",
]
