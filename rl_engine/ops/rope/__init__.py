# SPDX-License-Identifier: Apache-2.0
"""Package extension point; implementations are registered explicitly."""

from rl_engine.ops.rope.mot_qk_norm_rope import mot_qk_norm_rope

__all__ = ["mot_qk_norm_rope"]
