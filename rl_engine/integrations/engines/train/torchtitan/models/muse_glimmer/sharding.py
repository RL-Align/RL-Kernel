# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP seam of the strict TorchTitan Muse package (plan 6.3 "TP2 (milestone TP-F)", item 23).

TP1 is the deployment. This module keeps the TP-capable interface: the plan's placements
(column ``Shard(0)`` for q/k/v/gate and MLP gate/up, row ``Shard(1)`` for o/down, ``lm_head``
``Shard(0)``, no sequence parallel) and the L1 ``TPContext`` a TP>1 forward will carry
(collective ``collective_for_group(mesh["tp"].get_group())``). Until milestone TP-F exits,
:func:`tp_context` raises at any world > 1, before weights load; nothing falls back.
"""

from __future__ import annotations

from typing import Any

from rl_engine.models.muse_glimmer.model import TP1, TPContext

__all__ = ["COLUMN", "PLACEMENTS", "ROW", "tp_context"]

COLUMN, ROW = "Shard(0)", "Shard(1)"
PLACEMENTS = {
    "self_attn.q_proj": COLUMN,
    "self_attn.k_proj": COLUMN,
    "self_attn.v_proj": COLUMN,
    "self_attn.gate_proj": COLUMN,
    "self_attn.o_proj": ROW,
    "mlp.gate_proj": COLUMN,
    "mlp.up_proj": COLUMN,
    "mlp.down_proj": ROW,
    "lm_head": COLUMN,
}


def tp_context(world: int, rank: int = 0, group: Any = None) -> TPContext:
    """The L1 ``TPContext`` of this trainer rank: TP1, or the item-23 error."""
    from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (
        require_tp1,
    )

    require_tp1(world, "torchtitan Muse sharding")
    del rank, group
    return TP1
