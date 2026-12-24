# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""L1 ``TPContext`` from SGLang's TP group (plan item 23: TP-capable interface, TP1 deployment).

New for Muse ([I] ae646522b was TP1-only with no seam). ``tp_context`` builds the context for
any world size (the deterministic collective over SGLang's ``device_group``,
``collective_for_group``); the deployment entry point :func:`tp_context_from_sglang` raises
``TP>1 not yet qualified (milestone TP-F)`` before any weight loads until TP-F exits.
"""

from __future__ import annotations

from typing import Any

from rl_engine.models.muse_glimmer.model import TP1, TPContext

from .env import TP_NOT_QUALIFIED


def tp_context(world: int, rank: int, group: Any = None, *, qualified: bool = False) -> TPContext:
    if world == 1:
        return TP1
    if not qualified:
        raise RuntimeError(TP_NOT_QUALIFIED)
    from rl_engine.distributed.algorithms.collectives import collective_for_group

    return TPContext(collective_for_group(group), rank, world)


def tp_context_from_sglang() -> TPContext:
    from sglang.srt.distributed.parallel_state import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    world = int(get_tensor_model_parallel_world_size())
    rank = int(get_tensor_model_parallel_rank())
    if world != 1:
        raise RuntimeError(TP_NOT_QUALIFIED)
    return tp_context(world, rank)


def collective_readback(tp: TPContext) -> tuple[str, int]:
    """``(backend_id, calls)`` for the Gate 7 readback line ``RLK MuseGlimmer collective=<id>
    calls=<n> tp=<r>/<w>``: ``("none", 0)`` at TP1 (no collective exists); above TP1 the L1
    collective must report both (raise otherwise: an unreadable collective is not evidence)."""
    if tp.world == 1:
        return "none", 0
    coll = tp.collective
    backend_id, calls = getattr(coll, "backend_id", None), getattr(coll, "calls", None)
    if backend_id is None or calls is None:
        raise RuntimeError(f"collective {type(coll).__name__} reports no backend_id/calls readback")
    return str(backend_id), int(calls)
