# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant Triton kernels for Inkling 2 Mini (RFC #736, INK-56).

Fixed tiles, no autotune, no split-K inside a row, no atomics in backward,
``enable_fp_fusion=False``. See ``_common`` for the shared rules.
"""

from .attn_res import (
    MAX_QUERIES,
    MAX_SOURCES,
    block_attention_residual_multi_triton,
    block_attention_residual_triton,
)
from .expert_merge import merge_expert_rows_triton, update_block_residual_triton
from .message_gates import (
    X3_MAX_TOKENS,
    blend_cross_pass_message_triton,
    message_gate_forward_x3,
)
from .norm_clip import l2_clip_triton, log_scale_triton
from .relative_bias import project_relative_logits_triton
from .rmsnorm_tree import rmsnorm_tree_triton
from .sink_gate import attention_sink_gate_triton

__all__ = [
    "MAX_QUERIES",
    "MAX_SOURCES",
    "block_attention_residual_multi_triton",
    "X3_MAX_TOKENS",
    "message_gate_forward_x3",
    "rmsnorm_tree_triton",
    "attention_sink_gate_triton",
    "blend_cross_pass_message_triton",
    "block_attention_residual_triton",
    "l2_clip_triton",
    "log_scale_triton",
    "merge_expert_rows_triton",
    "project_relative_logits_triton",
    "update_block_residual_triton",
]
