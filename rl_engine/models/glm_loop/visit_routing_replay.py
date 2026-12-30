# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Replay of the experts that the rollout of GLM-5.4 recorded (RFC #1388 row 25)."""

import torch

from rl_engine.models.glm_loop.moe_router import expert_ids
from rl_engine.validation.cross_config.divergence import DivergenceReport, first_divergence


def slot_experts(
    logits: torch.Tensor, bias: torch.Tensor, trace: torch.Tensor, slot: int
) -> tuple[torch.Tensor, DivergenceReport | None]:
    """The experts recorded for ``slot``, and a report on where the router first chose others.

    ``trace`` holds the eight expert IDs of [tokens, slots, 8] in any order, so each visit of a core
    layer has its own. They return in the order of the router. A token that the rollout did not run
    has -1 there and keeps the choice of the router. Without a recorded token there is no report.
    """
    chosen = expert_ids(logits, bias)
    recorded = trace[:, slot] >= 0
    if not recorded.any():
        return chosen, None
    ids = torch.where(recorded, trace[:, slot], chosen).sort().values  # a tie goes to the lower ID
    keys = (torch.sigmoid(logits) + bias).gather(1, ids)
    experts = ids.gather(1, keys.argsort(descending=True, stable=True))
    return experts, first_divergence(
        chosen,
        experts,
        tensor_name=f"experts of slot {slot}",
        active_mask=recorded,
        axis_names=("token", "place"),
    )
