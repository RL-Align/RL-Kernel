# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public API for the CUDA (SM80+ / Hopper) BAGEL routed SwiGLU MLP."""

from rl_engine.backends.cuda.ffn.mot_swiglu_mlp import mot_swiglu_mlp
from rl_engine.contracts.operators.mot_routes import MotRoutes

__all__ = ["MotRoutes", "mot_swiglu_mlp"]
