# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public entry point for the CUDA/Hopper BAGEL routed projection."""

from rl_engine.backends.cuda.gemm.mot_routed_gemm import mot_routed_gemm

__all__ = ["mot_routed_gemm"]
