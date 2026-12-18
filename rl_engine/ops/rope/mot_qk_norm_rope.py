# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public entry point for the CUDA BAGEL routed Q/K RMSNorm + RoPE."""

from rl_engine.backends.cuda.rope.mot_qk_norm_rope import mot_qk_norm_rope

__all__ = ["mot_qk_norm_rope"]
