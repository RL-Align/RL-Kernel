# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Validate the communication backend shared by Qwen-Image TP operators."""
from rl_engine.reference.model_specific.qwenimage.tensor_parallel import validate_tp_rank


def collective_world(collective):
    if collective is None:
        return 1
    world = collective.world_size
    validate_tp_rank(world, collective.rank)
    if collective.backend_id != "cuda_ipc_fixed_tree":
        raise ValueError("Qwen-Image TP requires the CUDA deterministic collective")
    return world
