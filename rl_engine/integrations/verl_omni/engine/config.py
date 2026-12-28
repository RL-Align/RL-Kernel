# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Configs of the ``rl_kernel_h3`` actor engine (Hydra group ``diffusion/model_engine``).

``hydra_config/diffusion/engine/diffusion_rl_kernel_h3.yaml`` documents each option.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from verl.workers.config.engine import EngineConfig
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig

RL_KERNEL_H3_STRATEGY = "rl_kernel_h3"
# (tp, cp, dp) on 8 actor ranks. Every grid gives the bytes of the single-GPU run.
SUPPORTED_GRIDS = {(4, 2, 1), (4, 1, 2), (2, 1, 4), (1, 1, 8)}


def _check(name: str, value: Any, ok: bool, need: str) -> None:
    if not ok:
        raise ValueError(f"Invalid {name}: {value!r}. Must be {need}")


@dataclass
class RLKernelH3EngineConfig(EngineConfig):
    """RL-Kernel's TP x CP x DP grid on the default process group (verl sees DP = 1)."""

    _mutable_fields = EngineConfig._mutable_fields | {"strategy"}

    strategy: str = RL_KERNEL_H3_STRATEGY
    tp: int = 4
    cp: int = 2
    dp: int = 1
    rollout_tp: int = 0
    cp_mode: str = "ring"
    attention: str = "h3_full"
    lora_gemm: str = "ieee"
    sequence_parallel: bool | str = False
    strict_boundaries: bool = False
    refiner_lora: bool = True
    lora_seed: int = 0

    def __post_init__(self):
        super().__post_init__()
        grid, sp = (self.tp, self.cp, self.dp), self.sequence_parallel
        fed = self.rollout_tp in (0, self.tp) or (
            self.tp == self.cp == 1 and self.rollout_tp > 0 and self.dp % self.rollout_tp == 0
        )
        _check("strategy", self.strategy, self.strategy == RL_KERNEL_H3_STRATEGY, "rl_kernel_h3")
        _check("grid (tp, cp, dp)", grid, grid in SUPPORTED_GRIDS, f"in {sorted(SUPPORTED_GRIDS)}")
        _check("rollout_tp", self.rollout_tp, fed, "0, tp, or a divisor of dp on a tp=1 grid")
        _check("cp_mode", self.cp_mode, self.cp_mode in ("ring", "ulysses"), "ring or ulysses")
        _check("attention", self.attention, self.attention in ("h3_full", "fa4"), "h3_full or fa4")
        _check("lora_gemm", self.lora_gemm, self.lora_gemm in ("ieee", "fast"), "ieee or fast")
        _check("sequence_parallel", sp, isinstance(sp, bool) or sp == "auto", "a bool or 'auto'")
        if self.attention == "fa4" and self.cp_mode != "ulysses":
            raise ValueError("attention='fa4' needs cp_mode='ulysses'")
        if self.param_offload or self.optimizer_offload:
            raise ValueError("rl_kernel_h3 engine does not support offload")
        if self.strict_boundaries and self.refiner_lora:
            raise ValueError("strict_boundaries=True needs refiner_lora=False")


@dataclass
class RLKernelH3DiffusionActorConfig(DiffusionActorConfig):
    """Diffusion actor whose engine is the RL-Kernel H3 grid."""

    strategy: str = RL_KERNEL_H3_STRATEGY
    rl_kernel_h3: RLKernelH3EngineConfig = field(default_factory=RLKernelH3EngineConfig)
    fsdp_config: Any = None  # set by verl-omni's scripts, not read

    def __post_init__(self):
        super().__post_init__()
        _check("strategy", self.strategy, self.strategy == RL_KERNEL_H3_STRATEGY, "rl_kernel_h3")
        self.engine = self.rl_kernel_h3
