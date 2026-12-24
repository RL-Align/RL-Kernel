# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Canonical RoPE entry points, position rules, and layout helpers."""

from rl_engine.ops.rope.rope import (
    ROPE_LAYOUTS,
    RoPELayout,
    RoPELayoutPlan,
    apply_rope,
    apply_rope_2d_fp32,
    apply_rope_pytorch,
    build_rope_cos_sin,
    flatten_rotary_input,
    plan_rope_layout,
    prepare_rope_inputs,
    resolve_rotary_dim,
    restore_rotary_output,
    validate_rope_cos_sin,
)

__all__ = [
    "ROPE_LAYOUTS",
    "RoPELayout",
    "RoPELayoutPlan",
    "apply_rope",
    "apply_rope_2d_fp32",
    "apply_rope_pytorch",
    "build_rope_cos_sin",
    "flatten_rotary_input",
    "plan_rope_layout",
    "prepare_rope_inputs",
    "resolve_rotary_dim",
    "restore_rotary_output",
    "validate_rope_cos_sin",
]
