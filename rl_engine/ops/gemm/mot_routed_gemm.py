# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public entry point for the CUDA/Hopper BAGEL routed projection."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING or torch.version.hip is None:
    from rl_engine.backends.cuda.gemm.mot_routed_gemm import mot_routed_gemm
else:

    def mot_routed_gemm(*args, **kwargs):
        raise NotImplementedError("mot_routed_gemm requires NVIDIA CUDA SM80+, ROCm is unsupported")


__all__ = ["mot_routed_gemm"]
