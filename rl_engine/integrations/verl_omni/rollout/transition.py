# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict H3 transition: ``sample_h3_transition`` on RL-Kernel's ``h3_sample_previous_step``.

:func:`install_strict_transition` rebinds the name in every MiniMax H3 T2VA module that holds it:
the two adapters bind it at import, so rebinding ``common`` alone would not reach them. The
rollout's workers install it when they import ``worker_extension``, the actor when its engine
initializes.
"""

from __future__ import annotations

import importlib
from typing import Any

from ..digests import observe_transition

NAME = "sample_h3_transition"
_PACKAGE = "verl_omni.pipelines.minimax_h3_flow_grpo"
T2VA_MODULES = tuple(
    f"{_PACKAGE}.{name}"
    for name in ("common", "vllm_omni_rollout_adapter", "diffusers_training_adapter")
)


def strict_sample_h3_transition(
    scheduler: Any,
    sample,
    h3_velocity,
    step: int,
    *,
    noise_level: float,
    sde_type: str,
    generator=None,
    prev_sample=None,
    return_log_prob: bool = True,
):
    """Upstream's signature and 5-tuple ``(prev_sample, log_prob, mean, std_dev_t, sqrt_dt)``.

    RL-Kernel flips the velocity's sign itself, as upstream does, and refuses any ``sde_type`` but
    ``cps``. Every scored step is reported to ``digests``.
    """
    from rl_engine.models.minimax_h3.transition import h3_sample_previous_step

    out = h3_sample_previous_step(
        sample,
        h3_velocity,
        scheduler.sigmas,
        int(scheduler.index_for_timestep(scheduler.timesteps[step])),
        noise_level=float(noise_level),
        sde_type=sde_type,
        generator=generator,
        prev_sample=prev_sample,
        return_log_prob=return_log_prob,
    )
    if return_log_prob:
        observe_transition(h3_velocity, out[2])
    return out


def install_strict_transition() -> None:
    modules = [importlib.import_module(name) for name in T2VA_MODULES]
    if not all(hasattr(module, NAME) for module in modules):
        raise RuntimeError(f"verl-omni no longer defines {NAME} in all of {T2VA_MODULES}")
    for module in modules:
        setattr(module, NAME, strict_sample_h3_transition)
