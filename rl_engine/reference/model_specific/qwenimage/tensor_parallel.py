# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen-Image tensor-parallel sizes and rank validation."""

TP_SIZES = (1, 2, 4, 8)


def validate_tp_size(tp_world):
    if type(tp_world) is not int or tp_world not in TP_SIZES:
        raise ValueError("TP size must be 1, 2, 4 or 8")


def validate_tp_rank(tp_world, tp_rank):
    validate_tp_size(tp_world)
    if type(tp_rank) is not int or not 0 <= tp_rank < tp_world:
        raise ValueError("TP rank must be in [0, TP size)")
